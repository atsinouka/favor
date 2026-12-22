
import os
import torch
import numpy as np
import torch.nn.functional as F
import cv2
from src.renderer.util import vertex_normals, face_vertices 
from src.FLAME.lbs import vertices2landmarks


def load_probabilities_per_FLAME_triangle():
    """
    FLAME_masks_triangles.npy contains for each face area the indices of the triangles that belong to that area.
    Using that, we can assign a probability to each triangle based on the area it belongs to, and then sample for masking.
    """
    flame_masks_triangles = np.load('assets/FLAME_masks/FLAME_masks_triangles.npy', allow_pickle=True).item()

    area_weights = {
        'neck': 0.0,    # do not mask the neck
        'right_eyeball': 0.0,
        'right_ear': 0.0,
        'lips': 0.5,
        'nose': 0.5,
        'left_ear': 0.0,
        'eye_region': 1.0,
        'forehead':1.0, 
        'left_eye_region': 1.0, 
        'right_eye_region': 1.0,    # mask all the right eye region
        'face_clean': 1.0,
        'cleaner_lips': 1.0
    }

    face_probabilities = torch.zeros(9976)

    for area in area_weights.keys():
        face_probabilities[flame_masks_triangles[area]] = area_weights[area]

    return face_probabilities


def triangle_area(vertices):
    # Using the Shoelace formula to calculate the area of triangles in the xy plane
    # vertices is expected to be of shape (..., 3, 2) where the last dimension holds x and y coordinates.
    x1, y1 = vertices[..., 0, 0], vertices[..., 0, 1]
    x2, y2 = vertices[..., 1, 0], vertices[..., 1, 1]
    x3, y3 = vertices[..., 2, 0], vertices[..., 2, 1]

    # Shoelace formula for the area of a triangle given by coordinates (x1, y1), (x2, y2), (x3, y3)
    area = 0.5 * torch.abs(x1 * y2 + x2 * y3 + x3 * y1 - x2 * y1 - x3 * y2 - x1 * y3)
    return area



def random_barycentric(num=1):
    # Generate two random numbers for each set
    u, v = torch.rand(num), torch.rand(num)
    
    # Adjust the random numbers if they are outside the triangle
    outside_triangle = u + v > 1
    u[outside_triangle], v[outside_triangle] = 1 - u[outside_triangle], 1 - v[outside_triangle]
    
    # Calculate the barycentric coordinates
    alpha = 1 - (u + v)
    beta = u
    gamma = v
    
    # Combine the coordinates into a single tensor
    return torch.stack((alpha, beta, gamma), dim=1)


def masking(img, mask, extra_points, wr=15, rendered_mask=None, extra_noise=True, random_mask=0.01):
    # img: B x C x H x W
    # mask: B x 1 x H x W
    
    B, C, H, W = img.size()
    
    # dilate face mask, drawn from convex hull of face landmarks
    mask = 1-F.max_pool2d(1-mask, 2 * wr + 1, stride=1, padding=wr)
    
    # optionally remove the rendered mask 
    if rendered_mask is not None:
        mask = mask * (1 - rendered_mask) 

    masked_img = img * mask
    # add noise to extra in-face points
    if extra_noise:
        # normal around 1 with std 0.1
        noise_mult = torch.randn(extra_points.shape).to(img.device) * 0.05 + 1
        extra_points = extra_points * noise_mult

    # select random_mask percentage of pixels as centers to crop out 11x11 patches 
    if random_mask > 0:
        random_mask = torch.bernoulli(torch.ones((B, 1, H, W)) * random_mask).to(img.device)
        # dilate the mask to have 11x11 patches
        random_mask = 1 - F.max_pool2d(random_mask, 11, stride=1, padding=5)

        extra_points = extra_points * random_mask

    masked_img[extra_points > 0] = extra_points[extra_points > 0]

    masked_img = masked_img.detach()
    return masked_img



def point2ind(npoints, H):
    
    npoints = npoints * (H // 2) + H // 2
    npoints = npoints.long()
    npoints[...,1] = torch.clamp(npoints[..., 1], 0, H-1)
    npoints[...,0] = torch.clamp(npoints[..., 0], 0, H-1)
    
    return npoints


def transfer_pixels(img, points1, points2, rbound=None):

    B, C, H, W = img.size()
    retained_pixels = torch.zeros_like(img).to(img.device)

    if rbound is not None:      # Take only the valid points
        for bi in range(B):
            retained_pixels[bi, :, points2[bi, :rbound[bi], 1], points2[bi, :rbound[bi], 0]] = \
            img[bi, :, points1[bi, :rbound[bi], 1], points1[bi, :rbound[bi], 0]]
    else:
        retained_pixels[torch.arange(B).unsqueeze(-1), :, points2[..., 1], points2[..., 0]] = \
        img[torch.arange(B).unsqueeze(-1), :, points1[..., 1], points1[..., 0]]

    return retained_pixels


def mesh_based_mask_uniform_faces(flame_trans_verts, flame_faces, face_probabilities, mask_ratio=0.1, coords=None, IMAGE_SIZE=224):
    """
    This function samples points from the FLAME mesh based on the face probabilities and the mask ratio.
    """
    batch_size = flame_trans_verts.size(0)
    DEVICE = flame_trans_verts.device

    # if mask_ratio is single value, then use it as a ratio of the image size
    num_points_to_sample = int(mask_ratio * IMAGE_SIZE * IMAGE_SIZE)

    flame_faces_expanded = flame_faces.expand(batch_size, -1, -1)
    verts_for_sampling = flame_trans_verts.float()
    if not torch.isfinite(verts_for_sampling).all():
        warn_count = getattr(mesh_based_mask_uniform_faces, "_nonfinite_verts_warn_count", 0)
        if warn_count < 5:
            total_bad = int((~torch.isfinite(verts_for_sampling)).sum().item())
            print(
                f"[masking] Non-finite transformed vertices detected: bad_values={total_bad}. "
                f"Applying nan_to_num for mask sampling."
            )
            setattr(mesh_based_mask_uniform_faces, "_nonfinite_verts_warn_count", warn_count + 1)
        verts_for_sampling = torch.nan_to_num(verts_for_sampling, nan=0.0, posinf=0.0, neginf=0.0)

    if coords is None:
        # calculate face normals
        transformed_normals = vertex_normals(verts_for_sampling, flame_faces_expanded)
        transformed_face_normals = face_vertices(transformed_normals, flame_faces_expanded)
        transformed_face_normals = transformed_face_normals[:,:,:,2].mean(dim=-1).float()
        base_face_probabilities = face_probabilities.repeat(batch_size, 1).to(
            device=flame_trans_verts.device,
            dtype=torch.float32,
        )
        if base_face_probabilities.shape != transformed_face_normals.shape:
            raise ValueError(
                f"Face probability shape mismatch: probs={tuple(base_face_probabilities.shape)} "
                f"normals={tuple(transformed_face_normals.shape)}"
            )

        # # where the face normals are negative, set probability to 0
        face_probabilities = torch.where(
            transformed_face_normals < 0.05,
            base_face_probabilities,
            torch.zeros_like(transformed_face_normals, device=DEVICE),
        )
        # face_probabilities = torch.where(transformed_face_normals > 0, torch.ones_like(transformed_face_normals).to(flame_trans_verts.device), face_probabilities)

        # calculate xy area of faces and scale the probabilities by it
        fv = face_vertices(verts_for_sampling, flame_faces_expanded)
        xy_area = triangle_area(fv).float()
        xy_area = torch.nan_to_num(xy_area, nan=0.0, posinf=0.0, neginf=0.0)
        xy_area = torch.clamp(xy_area, min=0.0)

        face_probabilities = face_probabilities * xy_area
        face_probabilities = torch.nan_to_num(face_probabilities, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(face_probabilities).all():
            nan_count = torch.isnan(face_probabilities).sum().item()
            inf_count = torch.isinf(face_probabilities).sum().item()
            raise RuntimeError(
                f"Non-finite face probabilities before multinomial: nan={nan_count}, inf={inf_count}"
            )
        if (face_probabilities < 0).any():
            min_val = face_probabilities.min().item()
            raise RuntimeError(f"Negative face probabilities before multinomial (min={min_val})")

        prob_sums = face_probabilities.sum(dim=1)
        invalid_rows = prob_sums <= 0
        if invalid_rows.any():
            bad_rows = int(invalid_rows.sum().item())
            warn_count = getattr(mesh_based_mask_uniform_faces, "_invalid_prob_warn_count", 0)
            if warn_count < 5:
                print(
                    f"[masking] multinomial fallback triggered: invalid_rows={bad_rows}/{batch_size} "
                    f"(normal-filtered probs had non-positive sum)"
                )
                setattr(mesh_based_mask_uniform_faces, "_invalid_prob_warn_count", warn_count + 1)
            # Fallback: ignore normal-based masking for invalid rows but keep area weighting.
            fallback_probs = torch.clamp(base_face_probabilities * xy_area, min=0)
            face_probabilities[invalid_rows] = fallback_probs[invalid_rows]
            prob_sums = face_probabilities.sum(dim=1)
            still_invalid = prob_sums <= 0
            if still_invalid.any():
                # Last-resort fallback: ignore per-sample geometry and use static triangle priors.
                static_fallback_probs = torch.clamp(base_face_probabilities, min=0)
                face_probabilities[still_invalid] = static_fallback_probs[still_invalid]
                prob_sums = face_probabilities.sum(dim=1)
                still_invalid = prob_sums <= 0
            if still_invalid.any():
                bad = int(still_invalid.sum().item())
                min_area = float(xy_area.min().item())
                max_area = float(xy_area.max().item())
                min_sum = float(prob_sums.min().item())
                raise RuntimeError(
                    f"Invalid multinomial probabilities on {bad} rows after fallback "
                    f"(sum<=0). Check FLAME vertices/areas. "
                    f"xy_area[min,max]=[{min_area:.6e},{max_area:.6e}] prob_sum_min={min_sum:.6e}"
                )


        sampled_faces_indices = torch.multinomial(face_probabilities, num_points_to_sample, replacement=True).to(DEVICE)

        barycentric_coords = random_barycentric(num=batch_size*num_points_to_sample).to(DEVICE)
        barycentric_coords = barycentric_coords.view(batch_size, num_points_to_sample, 3)
    else:
        sampled_faces_indices = coords['sampled_faces_indices']
        barycentric_coords = coords['barycentric_coords']

    npoints = vertices2landmarks(verts_for_sampling, flame_faces, sampled_faces_indices, barycentric_coords)

    npoints = .5 * (1 + npoints) * IMAGE_SIZE
    npoints = npoints.long()
    npoints[...,1] = torch.clamp(npoints[..., 1], 0, IMAGE_SIZE-1)
    npoints[...,0] = torch.clamp(npoints[..., 0], 0, IMAGE_SIZE-1)

    #mask = torch.zeros((flame_output['trans_verts'].size(0), 1, self.config.image_size, self.config.image_size)).to(flame_output['trans_verts'].device)

    #mask[torch.arange(batch_size).unsqueeze(-1), :, npoints[..., 1], npoints[..., 0]] = 1        

    # npoints: (batch_size, num_points_to_sample, 2) where 2 is the coordinates
    return npoints, {'sampled_faces_indices':sampled_faces_indices, 'barycentric_coords':barycentric_coords}
