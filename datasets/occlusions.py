"""Synthetic hand / object occlusions that move across the face (used to train FAVOR's robustness to occlusions).

Occluder images and masks come from the NatOcc data of
"Delving into High-Quality Synthetic Face Occlusion Segmentation Datasets" (Voo et al., CVPRW 2022),
https://github.com/kennyvoo/face-occlusion-generation. `paste_over` follows https://github.com/isarandi/synthetic-occlusion.
"""
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import imutils
import numpy as np


# sub-folders of the NatOcc occluder data: category -> accepted (image dir, mask dir) names, first found is used.
# '11k-hands_img'/'11k-hands_mask' is the layout of the NatOcc README.
OCCLUDER_DIRS = {
    'hands': [('11k-hands_img', '11k-hands_mask'), ('hand_sample', 'hand_sample_mask')],
    'objects': [('object_image_sr', 'object_image_x4')],
}


def find_occluder_dirs(occluders_root):
    """Return {category: (image dir, mask dir)} for the folder names present under occluders_root."""
    found = {}
    for category, candidates in OCCLUDER_DIRS.items():
        for img_dir, mask_dir in candidates:
            img_dir, mask_dir = os.path.join(occluders_root, img_dir), os.path.join(occluders_root, mask_dir)
            if os.path.isdir(img_dir) and os.path.isdir(mask_dir):
                found[category] = (img_dir, mask_dir)
                break
        else:
            names = ' or '.join(f'{i}/ + {m}/' for i, m in candidates)
            raise FileNotFoundError(f'No {category} occluders in {occluders_root}: expected {names}')
    return found

occl_cache = None


def get_occluderNmask(img_path, mask_path):
    """Load an occluder and its mask, cropped to the mask's bounding box (black background)."""
    occluder_img = cv2.cvtColor(cv2.imread(img_path, -1), cv2.COLOR_BGR2RGB)
    occluder_mask = cv2.cvtColor(cv2.imread(mask_path), cv2.COLOR_BGR2GRAY)
    occluder_mask = cv2.resize(occluder_mask, (occluder_img.shape[1], occluder_img.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    occluder_img = cv2.bitwise_and(occluder_img, occluder_img, mask=occluder_mask)

    x, y, w, h = cv2.boundingRect(occluder_mask)
    return occluder_img[y:y + h, x:x + w], occluder_mask[y:y + h, x:x + w]


class OccluderList:
    """Occluder image/mask pairs, decoded on first use; keeps at most `max_cache` decoded pairs in memory."""
    def __init__(self, pairs, max_cache=128):
        self.pairs = pairs
        self.max_cache = max_cache
        self.cache = {}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        index = int(index)
        if index not in self.cache:
            if len(self.cache) >= self.max_cache:
                self.cache.pop(next(iter(self.cache)))  # drop the oldest entry
            self.cache[index] = get_occluderNmask(*self.pairs[index])
        return self.cache[index]


def build_occl_cache(occluders_root):
    """Index occluder files per category; images are decoded when first sampled."""
    cache = {}
    for category, (img_dir, mask_dir) in find_occluder_dirs(occluders_root).items():
        pairs = []
        for fname in sorted(os.listdir(img_dir)):
            mask_path = os.path.join(mask_dir, os.path.splitext(fname)[0] + '.png')
            if os.path.exists(mask_path):
                pairs.append((os.path.join(img_dir, fname), mask_path))
        cache[category] = OccluderList(pairs)
    print('Found occluders:', {category: len(items) for category, items in cache.items()})
    return cache


def get_occl_cache(occluders_root):
    global occl_cache
    if occl_cache is None:
        occl_cache = build_occl_cache(occluders_root)
    return occl_cache


def augment_occluder(aug, occluder_img, occluder_mask, src_rect):
    """Resize the occluder relative to the face area, apply the albumentations pipeline `aug` and return an RGBA occluder."""
    _, _, ow, oh = cv2.boundingRect(occluder_mask)
    if ow * oh == 0:
        scale_factor = 0.13
    else:
        scale_factor = np.sqrt((src_rect[2] * src_rect[3]) / (ow * oh) * np.random.uniform(0.5, 1))

    new_size = tuple(np.round(np.array([occluder_img.shape[1], occluder_img.shape[0]]) * scale_factor).astype(int))
    occluder_img = cv2.resize(occluder_img, new_size, interpolation=cv2.INTER_LANCZOS4)
    occluder_mask = cv2.resize(occluder_mask, new_size, interpolation=cv2.INTER_LANCZOS4)

    transformed = aug(image=occluder_img, mask=occluder_mask)
    occluder_img, occluder_mask = transformed['image'], transformed['mask']

    occluder_img = cv2.cvtColor(occluder_img, cv2.COLOR_RGB2RGBA)
    occluder_img[:, :, 3] = occluder_mask
    return occluder_img, occluder_mask


def paste_over(im_src, occluder_mask, im_dst, dst_mask, center, occlusion_mask):
    """Alpha-blend the RGBA image `im_src` onto `im_dst` (in place), centered at `center`.
    Parts outside `im_dst` are cropped. Also updates the face mask `dst_mask` and the `occlusion_mask`."""
    wh_src = np.asarray([im_src.shape[1], im_src.shape[0]])
    wh_dst = np.asarray([im_dst.shape[1], im_dst.shape[0]])

    raw_start_dst = np.round(center).astype(np.int32) - wh_src // 2
    raw_end_dst = raw_start_dst + wh_src
    start_dst = np.clip(raw_start_dst, 0, wh_dst)
    end_dst = np.clip(raw_end_dst, 0, wh_dst)
    start_src = start_dst - raw_start_dst
    end_src = wh_src + (end_dst - raw_end_dst)

    dst_slice = (slice(start_dst[1], end_dst[1]), slice(start_dst[0], end_dst[0]))
    src_slice = (slice(start_src[1], end_src[1]), slice(start_src[0], end_src[0]))
    region_dst = im_dst[dst_slice]
    region_src = im_src[src_slice]
    occluder_mask = occluder_mask[src_slice]

    # soft alpha at the occluder borders
    alpha = region_src[..., 3:].astype(np.float32) / 255
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8), iterations=1)
    alpha = np.expand_dims(cv2.GaussianBlur(alpha, (5, 5), 0), axis=2)

    occlusion_mask[dst_slice] = cv2.add(occlusion_mask[dst_slice], occluder_mask)
    dst_mask[dst_slice] = cv2.subtract(dst_mask[dst_slice], occluder_mask)
    im_dst[dst_slice] = alpha * region_src[..., 0:3] + (1 - alpha) * region_dst
    return im_dst, dst_mask, occlusion_mask


@dataclass
class OcclusionPlan:
    """An occluder moving along a curved path over a number of frames."""
    occluder_img: np.ndarray
    occluder_mask: np.ndarray
    start_coord: Tuple[float, float]
    num_frames: int
    path: Optional[List[Tuple[float, float]]] = None
    rotation_per_frame: float = 0.0


def quadratic_bezier(t, p0, p1, p2):
    return (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def _get_point_outside_border(image_size, margin):
    edge = random.choice(['top', 'bottom', 'left', 'right'])
    if edge == 'top':
        return np.array([np.random.uniform(0, image_size), -margin])
    elif edge == 'bottom':
        return np.array([np.random.uniform(0, image_size), image_size + margin])
    elif edge == 'left':
        return np.array([-margin, np.random.uniform(0, image_size)])
    else:  # right
        return np.array([image_size + margin, np.random.uniform(0, image_size)])


def generate_curved_occlusion_plan(occluder_img_aug, occluder_mask_aug, random_length, image_size=224, margin=20):
    """The occluder enters from outside the image, passes over the mouth area (Bezier curve) and leaves, while rotating."""
    mouth_pos = np.array([image_size / 2, image_size * 0.6])
    p0 = _get_point_outside_border(image_size, margin)
    p2 = _get_point_outside_border(image_size, margin)
    while np.sign(p0[0]) == np.sign(p2[0]) and np.sign(p0[1]) == np.sign(p2[1]):
        p2 = _get_point_outside_border(image_size, margin)
    p1 = 2 * mouth_pos - 0.5 * (p0 + p2)
    p1 = np.clip(p1, 0, image_size - 1)

    path = [tuple(quadratic_bezier(i / (random_length - 1), p0, p1, p2)) for i in range(random_length)]
    total_rotation = np.random.uniform(10, 120) * np.random.choice([-1, 1])
    return OcclusionPlan(
        occluder_img=occluder_img_aug,
        occluder_mask=occluder_mask_aug,
        start_coord=path[0],
        num_frames=random_length,
        path=path,
        rotation_per_frame=total_rotation
    )


def occlude_images(cropped_image, inverted_mask, plan, frame_idx):
    """Paste the occluder of `plan` onto one frame. Returns (occluded image, face mask, occlusion mask)."""
    src_img, src_mask = cropped_image, inverted_mask

    if frame_idx < len(plan.path):
        occluder_coord = plan.path[frame_idx]
    else:
        occluder_coord = plan.path[-1]

    occluder_img = plan.occluder_img.copy()
    occluder_mask = plan.occluder_mask.copy()
    occluder_coord = tuple(map(float, occluder_coord))

    # smooth (eased) rotation along the path
    t = frame_idx / (plan.num_frames - 1)
    eased_progress = (1 - np.cos(np.pi * t)) / 2
    rotation_angle = plan.rotation_per_frame * eased_progress
    occluder_img = imutils.rotate_bound(occluder_img, rotation_angle)
    occluder_mask = imutils.rotate_bound(occluder_mask, rotation_angle)

    occlusion_mask = np.zeros(src_mask.shape, np.uint8)
    occluder_img = cv2.cvtColor(occluder_img, cv2.COLOR_BGR2BGRA)
    occluder_img[..., 3] = occluder_mask

    return paste_over(occluder_img, occluder_mask, src_img, src_mask, occluder_coord, occlusion_mask)
