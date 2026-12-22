import os
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
from tqdm import tqdm

# Supported extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")



# update gather_unprocessed signature and logic:
def gather_unprocessed(input_dir, output_dir, extensions, exclude_list):
    todo = []
    for root, _, files in os.walk(input_dir):
        for fname in files:
            # skip if any exclude substring in dir path or filename
            if any(excl in root or excl in fname for excl in exclude_list):
                continue
            if fname.lower().endswith(extensions):
                in_path = os.path.join(root, fname)
                rel = os.path.relpath(in_path, input_dir)
                out_rel = os.path.splitext(rel)[0] + ".npz"
                out_path = os.path.join(output_dir, out_rel)
                if os.path.exists(out_path):
                    continue
                todo.append(in_path)
    todo.sort()
    return todo



def draw_landmarks_on_image(rgb_image, detection_result):
    annotated = np.copy(rgb_image)
    for face_landmarks in detection_result.face_landmarks:
        proto = landmark_pb2.NormalizedLandmarkList()
        proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
            for lm in face_landmarks
        ])
        # Tessellation
        solutions.drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=proto,
            connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
                .get_default_face_mesh_tesselation_style()
        )
        # Contours
        solutions.drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=proto,
            connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
                .get_default_face_mesh_contours_style()
        )
        # Irises
        solutions.drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=proto,
            connections=mp.solutions.face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
                .get_default_face_mesh_iris_connections_style()
        )
    return annotated


def process_image(img_path):
    rel = os.path.relpath(img_path, root_path)
    base = os.path.splitext(rel)[0]
    out_file = os.path.join(output_path, base + ".npz")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"[ERROR] Cannot read {img_path}")
        return
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    base_opts = python.BaseOptions(model_asset_path='assets/face_landmarker.task')
    opts = vision.FaceLandmarkerOptions(base_options=base_opts,
                                        output_face_blendshapes=False,
                                        output_facial_transformation_matrixes=False,
                                        num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(opts)
    result = detector.detect(mp_img)

    if not result.face_landmarks:
        landmarks = np.zeros((1, 478, 3), dtype=np.float32)
        mask = np.zeros((1,), dtype=np.uint8)
    else:
        lm_np = np.zeros((478, 3), dtype=np.float32)
        for i, lm in enumerate(result.face_landmarks[0]):
            lm_np[i] = [lm.x * w, lm.y * h, lm.z]
        landmarks = lm_np[None, ...]
        mask = np.ones((1,), dtype=np.uint8)

    np.savez(out_file, landmarks=landmarks, mask=mask)

    if visualize:
        vis_file = os.path.join(out_vis, rel)
        os.makedirs(os.path.dirname(vis_file), exist_ok=True)
        annotated = draw_landmarks_on_image(bgr, result)
        cv2.imwrite(vis_file, annotated)


def process_video(video_path):
    rel = os.path.relpath(video_path, root_path)
    base = os.path.splitext(rel)[0]
    out_file = os.path.join(output_path, base + ".npz")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if visualize:
        vis_video = os.path.join(out_vis, rel)
        os.makedirs(os.path.dirname(vis_video), exist_ok=True)
        writer = cv2.VideoWriter(vis_video,
                                 cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (width, height))

    base_opts = python.BaseOptions(model_asset_path='assets/face_landmarker.task')
    opts = vision.FaceLandmarkerOptions(base_options=base_opts,
                                        output_face_blendshapes=False,
                                        output_facial_transformation_matrixes=False,
                                        num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(opts)

    landmarks_seq = []
    mask_seq = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        det_res = detector.detect(mp_img)

        if not det_res.face_landmarks:
            landmarks_seq.append(np.zeros((478, 3), dtype=np.float32))
            mask_seq.append(0)
        else:
            lm_np = np.zeros((478, 3), dtype=np.float32)
            for i, lm in enumerate(det_res.face_landmarks[0]):
                lm_np[i] = [lm.x * width, lm.y * height, lm.z]
            landmarks_seq.append(lm_np)
            mask_seq.append(1)

        if visualize:
            annotated = draw_landmarks_on_image(frame, det_res)
            writer.write(annotated)

    cap.release()
    if visualize:
        writer.release()

    landmarks_arr = np.stack(landmarks_seq, axis=0)
    mask_arr = np.array(mask_seq, dtype=np.uint8)
    if landmarks_arr.shape[0] != total_frames:
        print(f"[WARN] Frame count mismatch for {video_path}: got {landmarks_arr.shape[0]}, expected {total_frames}")
    np.savez(out_file, landmarks=landmarks_arr, mask=mask_arr)


def process_entry(path):
    """Dispatch each path to the correct processor based on extension."""
    if path.lower().endswith(VIDEO_EXTENSIONS):
        process_video(path)
    else:
        process_image(path)


def main():
    global root_path, output_path, out_vis, visualize
    parser = argparse.ArgumentParser(
        description="Process images and videos recursively with MediaPipe face landmarker."
    )
    parser.add_argument("--root_path", type=str, required=True,
                        help="Root directory of input images/videos.")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Root directory to save .npz outputs.")
    parser.add_argument("--out_vis", type=str, default=None,
                        help="Directory to save visualizations (optional).")
    parser.add_argument("--num_workers", type=int, default=16,
                        help="Number of workers for parallel processing.")
    parser.add_argument(
        "--exclude", nargs="*", default=[],
        help="list of substrings; skip any file whose path contains one"
    )

    args = parser.parse_args()

    root_path = args.root_path
    output_path = args.output_path
    out_vis = args.out_vis
    visualize = out_vis is not None
    if visualize:
        os.makedirs(out_vis, exist_ok=True)
    os.makedirs(output_path, exist_ok=True)

    # Gather files
    work_list = []
    work_list  = gather_unprocessed(root_path, output_path, VIDEO_EXTENSIONS, args.exclude)
    work_list += gather_unprocessed(root_path, output_path, IMAGE_EXTENSIONS, args.exclude)
    # work_list_2 = []
    # for video in work_list:
    #     # if "down" not in video and "top" not in video:
    #         # continue
    #     work_list_2.append(video)
    # work_list = work_list_2

    print(f"[INFO] Found {len(work_list)} files to process ({len([p for p in work_list if p.lower().endswith(VIDEO_EXTENSIONS)])} videos / {len([p for p in work_list if p.lower().endswith(IMAGE_EXTENSIONS)])} images)")
    if not work_list:
        return

    # raise
    # Parallel processing
    with Pool(args.num_workers) as pool:
        for _ in tqdm(pool.imap_unordered(process_entry, work_list), total=len(work_list)):
            pass


if __name__ == "__main__":
    main()
