import os
import cv2
import numpy as np
import argparse
from tqdm import tqdm
import multiprocessing as mp
import time

# iBUG dependencies
from ibug.face_detection import RetinaFacePredictor
from ibug.face_alignment import FANPredictor

# Supported extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4",)


def pick_largest_face(detections):
    max_area = -1
    best_face = None
    for det in detections:
        x1, y1, x2, y2 = det[:4]
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            best_face = det
    return best_face


def pick_closest_face(detections, prev_center):
    min_dist = float("inf")
    best_face = None
    px, py = prev_center
    for det in detections:
        x1, y1, x2, y2 = det[:4]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        dist = (cx - px)**2 + (cy - py)**2
        if dist < min_dist:
            min_dist = dist
            best_face = det
    return best_face


def process_video(video_path, face_detector, landmark_detector,
                  input_root, output_root, visualize=False, vis_root=None):
    rel = os.path.relpath(video_path, input_root)
    base = os.path.splitext(rel)[0]
    out_file = os.path.join(output_root, base + ".npz")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    video_name = os.path.basename(video_path)
    print(f"[INFO] Processing {video_name}")
    total_start = time.time()

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if visualize:
        vis_path = os.path.join(vis_root, rel)
        os.makedirs(os.path.dirname(vis_path), exist_ok=True)
        writer = cv2.VideoWriter(
            vis_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )

    landmarks_list, mask_list, score_list = [], [], []
    cx = cy = None
    times = {'read':0,'detect':0,'landmark':0,'vis':0}

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        times['read'] += time.time() - t0
        if not ret:
            break

        t1 = time.time()
        detections = face_detector(frame, rgb=False)
        times['detect'] += time.time() - t1

        if len(detections) == 0:
            landmarks_list.append(np.zeros((68,2), dtype=np.float32))
            mask_list.append(0)
            score_list.append(np.zeros((68,), dtype=np.float32))
            continue

        if len(detections) > 1:
            if cx is None:
                detections = [pick_largest_face(detections)]
            else:
                detections = [pick_closest_face(detections, (cx, cy))]
        x1,y1,x2,y2 = detections[0][:4]
        cx = 0.5*(x1+x2); cy = 0.5*(y1+y2)
        detections = np.asarray(detections)

        t2 = time.time()
        landmarks, scores = landmark_detector(frame, detections, rgb=False)
        times['landmark'] += time.time() - t2

        landmarks_list.append(landmarks[0])
        mask_list.append(1)
        score_list.append(scores[0])

        if visualize:
            t3 = time.time()
            vis_img = frame.copy()
            for (x,y) in landmarks[0]:
                cv2.circle(vis_img, (int(x),int(y)), 2, (0,255,0), -1)
            writer.write(vis_img)
            times['vis'] += time.time() - t3

    cap.release()
    if visualize:
        writer.release()

    if len(landmarks_list) != total_frames:
        print(f"[ERROR] Frame count mismatch for {video_name}, skipping.")
        return False

    np.savez(out_file,
             landmarks=np.stack(landmarks_list),
             mask=np.array(mask_list, dtype=np.uint8),
             scores=np.stack(score_list))

    total_time = time.time() - total_start
    print(f"[TIMING] {video_name} Total: {total_time:.2f}s | "
          f"Detect: {times['detect']:.2f}s | Landmarks: {times['landmark']:.2f}s")
    return True


def process_image(image_path, face_detector, landmark_detector,
                  input_root, output_root, visualize=False, vis_root=None):
    rel = os.path.relpath(image_path, input_root)
    base = os.path.splitext(rel)[0]
    out_file = os.path.join(output_root, base + ".npz")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    img_name = os.path.basename(image_path)
    print(f"[INFO] Processing image {img_name}")
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Could not read {img_name}")
        return False

    detections = face_detector(img, rgb=False)
    if len(detections) == 0:
        landmarks = np.zeros((1,68,2), dtype=np.float32)
        mask = np.zeros((1,), dtype=np.uint8)
        scores = np.zeros((1,68), dtype=np.float32)
    else:
        if len(detections) > 1:
            detections = [pick_largest_face(detections)]
        detections = np.asarray(detections)
        lms, scr = landmark_detector(img, detections, rgb=False)
        landmarks = lms[0][None,...]
        scores = scr[0][None,...]
        mask = np.ones((1,), dtype=np.uint8)

    np.savez(out_file, landmarks=landmarks, mask=mask, scores=scores)

    if visualize:
        vis_path = os.path.join(vis_root, rel)
        os.makedirs(os.path.dirname(vis_path), exist_ok=True)
        vis_img = img.copy()
        if mask[0]:
            for (x,y) in landmarks[0]:
                cv2.circle(vis_img, (int(x),int(y)), 2, (0,255,0), -1)
        cv2.imwrite(vis_path, vis_img)
    return True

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



def process_chunk(video_list, device_id, input_root, output_root,
                  visualize=False, vis_root=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    device_str = "cuda:0"
    print(f"[INFO] GPU {device_id} init with {len(video_list)} videos")
    face_detector = RetinaFacePredictor(threshold=0.8, device=device_str,
                                        model=RetinaFacePredictor.get_model("mobilenet0.25"))
    landmark_detector = FANPredictor(device=device_str,
                                     model=FANPredictor.get_model("2dfan2_alt"))
    skipped = 0
    for vid in tqdm(video_list, desc=f"GPU {device_id}"):
        if not process_video(vid, face_detector, landmark_detector,
                             input_root, output_root,
                             visualize, vis_root):
            skipped += 1
    print(f"[INFO] GPU {device_id} done, skipped {skipped} videos")


def process_chunk_images(image_list, device_id, input_root, output_root,
                         visualize=False, vis_root=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    device_str = "cuda:0"
    print(f"[INFO] GPU {device_id} init with {len(image_list)} images")
    face_detector = RetinaFacePredictor(threshold=0.8, device=device_str,
                                        model=RetinaFacePredictor.get_model("mobilenet0.25"))
    landmark_detector = FANPredictor(device=device_str,
                                     model=FANPredictor.get_model("2dfan2_alt"))
    skipped = 0
    for img in tqdm(image_list, desc=f"GPU {device_id} IMG"):
        if not process_image(img, face_detector, landmark_detector,
                             input_root, output_root,
                             visualize, vis_root):
            skipped += 1
    print(f"[INFO] GPU {device_id} image pass done, skipped {skipped} images")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input root folder")
    parser.add_argument("--output", required=True, help="Output root folder")
    parser.add_argument("--visualize", default=None, help="Vis folder (None to disable)")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs")
    parser.add_argument(
        "--exclude", nargs="*", default=[],
        help="list of substrings; skip any file whose path contains one"
    )
    args = parser.parse_args()

    input_root = args.input
    output_root = args.output
    vis_root = args.visualize
    num_gpus = max(1, args.num_gpus)

    os.makedirs(output_root, exist_ok=True)
    visualize = vis_root is not None and vis_root.lower() != "none"
    if visualize:
        os.makedirs(vis_root, exist_ok=True)

    all_videos = gather_unprocessed(input_root, output_root, VIDEO_EXTENSIONS, args.exclude)
    all_images = gather_unprocessed(input_root, output_root, IMAGE_EXTENSIONS, args.exclude)

    if not all_videos and not all_images:
        print("No videos or images to process in", input_root)
        return

    if all_videos:
        chunk_size = (len(all_videos) + num_gpus - 1) // num_gpus
        chunks = [all_videos[i:i+chunk_size] for i in range(0, len(all_videos), chunk_size)]
        procs = []
        for gpu_id, chunk in enumerate(chunks):
            p = mp.Process(target=process_chunk, args=(chunk, gpu_id,
                                                     input_root, output_root,
                                                     visualize, vis_root))
            p.start(); procs.append(p)
        for p in procs: p.join()
        print("[INFO] Video processing finished.")
    else:
        print("[INFO] No .mp4 videos to process.")

    if all_images:
        chunk_size = (len(all_images) + num_gpus - 1) // num_gpus
        img_chunks = [all_images[i:i+chunk_size] for i in range(0, len(all_images), chunk_size)]
        procs = []
        for gpu_id, chunk in enumerate(img_chunks):
            p = mp.Process(target=process_chunk_images, args=(chunk, gpu_id,
                                                           input_root, output_root,
                                                           visualize, vis_root))
            p.start(); procs.append(p)
        for p in procs: p.join()
        print("[INFO] Image processing finished.")
    else:
        print("[INFO] No standalone images to process.")


if __name__ == "__main__":
    main()
