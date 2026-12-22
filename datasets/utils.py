import cv2
import numpy as np
from skimage.transform import estimate_transform

def create_mask(landmarks, shape, extend_to_forehead=False):
    # Convert landmarks to the required format for convexHull function
    # check if nans are present
    # if np.isnan(landmarks).any():
        # print(landmarks[0])
        # raise ValueError("Landmarks contain NaN values.")
    landmarks = landmarks.astype(np.int32)[...,:2]
    # print(landmarks)
    if extend_to_forehead:
        # move eyebrows up by 20 pixels
        landmarks[19:27,1] -= 25
        # move left eyebrows a bit to the left
        landmarks[19:22,0] -= 10

    # Get the convex hull
    hull = cv2.convexHull(landmarks)

    # Create an empty mask of the same size as the input shape
    mask = np.ones(shape, dtype=np.uint8)

    # Fill the inside of the convex hull with 0 in the mask
    cv2.fillConvexPoly(mask, hull, 0)

    return mask

# these are the indices of the mediapipe landmarks that correspond to the mediapipe landmark barycentric coordinates provided by FLAME2020
mediapipe_indices = [276, 282, 283, 285, 293, 295, 296, 300, 334, 336,  46,  52,  53,
        55,  63,  65,  66,  70, 105, 107, 249, 263, 362, 373, 374, 380,
       381, 382, 384, 385, 386, 387, 388, 390, 398, 466,   7,  33, 133,
       144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246,
       168,   6, 197, 195,   5,   4, 129,  98,  97,   2, 326, 327, 358,
         0,  13,  14,  17,  37,  39,  40,  61,  78,  80,  81,  82,  84,
        87,  88,  91,  95, 146, 178, 181, 185, 191, 267, 269, 270, 291,
       308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409,
       415]


from skimage import transform as trans

def estimate_norm(lmk, image_size=112,mode='arcface'):
    arcface_dst = np.array(
        [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041]],
        dtype=np.float32)

    assert lmk.shape == (5, 2)
    assert image_size%112==0 or image_size%128==0
    if image_size%112==0:
        ratio = float(image_size)/112.0
        diff_x = 0
    else:
        ratio = float(image_size)/128.0
        diff_x = 8.0*ratio
    dst = arcface_dst * ratio
    dst[:,0] += diff_x
    tform = trans.SimilarityTransform()
    tform.estimate(lmk, dst)
    M = tform.params[0:2, :]
    return M



def estimate_crop_transform(bbox, scale=1.0, image_size=224):
    if isinstance(scale, list):
        scale = np.random.uniform(scale[0], scale[1])

    left, top, right, bottom = bbox

    old_size = (right - left + bottom - top) / 2
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])

    size = int(old_size * scale)

    # crop image
    src_pts = np.array([[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                        [center[0] + size / 2, center[1] - size / 2]])
    DST_PTS = np.array([[0, 0], [0, image_size - 1], [image_size - 1, 0]])
    tform = estimate_transform('similarity', src_pts, DST_PTS)

    swap_scale = ((center[0] + size/2)-(center[0] - size/2))/(image_size-1)

    return tform, swap_scale


import numpy as np

def apply_tform_to_landmarks(landmarks, M):
    """
    Applies a 2D affine transformation matrix to facial landmarks.

    Parameters:
    -----------
    landmarks : np.ndarray
        A NumPy array of shape (68, 2) for a single frame or (N, 68, 2) for a sequence of frames,
        representing 2D facial landmarks.

    M : np.ndarray
        A 2x3 or 3x3 affine transformation matrix.

    Returns:
    --------
    np.ndarray
        Transformed landmarks with the same shape as the input (68, 2) or (N, 68, 2).
    """
    single_frame = False
    if landmarks.ndim == 2:
        landmarks = landmarks[np.newaxis, ...]
        single_frame = True

    N, K, _ = landmarks.shape
    landmarks_homogeneous = np.concatenate([landmarks, np.ones((N, K, 1))], axis=-1)  # (N, 68, 3)

    # Ensure M is 3x3
    if M.shape == (2, 3):
        M_full = np.vstack([M, np.array([[0, 0, 1]])])
    else:
        M_full = M

    transformed = (landmarks_homogeneous @ M_full.T)[..., :2]  # (N, 68, 2)

    return transformed[0] if single_frame else transformed
