import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import soundfile as sf


@dataclass
class VocaSample:
    subject_id: str
    sentence_id: str
    image_paths: list
    ply_paths: list
    wav_path: Path


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
REPO_ROOT = Path(__file__).resolve().parents[2]


def _frame_idx_from_name(path):
    parts = path.stem.split(".")
    if len(parts) < 2:
        raise ValueError(f"Unexpected frame filename format: {path.name}")
    return int(parts[1])


def _load_vocaset_ply(path):
    with open(path, "rb") as stream:
        header = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PLY header has no end_header marker: {path}")
            decoded = line.decode("ascii").strip()
            header.append(decoded)
            if decoded == "end_header":
                break

        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"Expected binary little-endian PLY: {path}")
        vertex_line = next((line for line in header if line.startswith("element vertex ")), None)
        face_line = next((line for line in header if line.startswith("element face ")), None)
        if vertex_line is None or face_line is None:
            raise ValueError(f"PLY is missing vertex or face counts: {path}")
        if header.count("property float x") != 1 or header.count("property float y") != 1:
            raise ValueError(f"Unexpected VOCASET vertex layout: {path}")
        if header.count("property float z") != 1 or "property list uchar int vertex_indices" not in header:
            raise ValueError(f"Unexpected VOCASET face layout: {path}")

        num_vertices = int(vertex_line.rsplit(" ", 1)[1])
        num_faces = int(face_line.rsplit(" ", 1)[1])
        vertices = np.fromfile(stream, dtype="<f4", count=num_vertices * 3).reshape(num_vertices, 3)
        face_dtype = np.dtype([("count", "u1"), ("indices", "<i4", (3,))])
        face_data = np.fromfile(stream, dtype=face_dtype, count=num_faces)
        if len(face_data) != num_faces or not np.all(face_data["count"] == 3):
            raise ValueError(f"Expected {num_faces} triangular faces in {path}")
        return vertices.copy(), face_data["indices"].astype(np.int64, copy=True)


def collect_vocaset_samples(root_path, camera_name, subject_ids=None, max_sentences_per_subject=-1):
    root = Path(root_path)
    if not root.exists():
        raise FileNotFoundError(f"VOCASET root not found: {root}")

    subject_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("FaceTalk_"))
    if subject_ids is not None:
        subject_dirs = [p for p in subject_dirs if p.name in set(subject_ids)]

    sentence_re = re.compile(r"^sentence\d+$")
    samples = []
    for subject_dir in subject_dirs:
        sentence_dirs = sorted(
            d for d in subject_dir.iterdir() if d.is_dir() and sentence_re.match(d.name)
        )
        if max_sentences_per_subject > 0:
            sentence_dirs = sentence_dirs[:max_sentences_per_subject]
        for sentence_dir in sentence_dirs:
            sentence_id = sentence_dir.name
            wav_path = subject_dir / f"{sentence_id}.wav"
            image_paths = sorted(
                sentence_dir.glob(f"{sentence_id}.*.{camera_name}.jpg"), key=_frame_idx_from_name
            )
            ply_paths = sorted(sentence_dir.glob(f"{sentence_id}.*.ply"), key=_frame_idx_from_name)
            if not wav_path.exists() or not image_paths or not ply_paths:
                continue
            image_map = {_frame_idx_from_name(p): p for p in image_paths}
            ply_map = {_frame_idx_from_name(p): p for p in ply_paths}
            common = sorted(set(image_map) & set(ply_map))
            if common:
                samples.append(
                    VocaSample(
                        subject_dir.name,
                        sentence_id,
                        [image_map[i] for i in common],
                        [ply_map[i] for i in common],
                        wav_path,
                    )
                )

    if not samples:
        raise ValueError(f"No valid VOCASET samples found in {root} for camera {camera_name}.")
    return samples


def load_ply_sequence(ply_paths):
    if not ply_paths:
        raise ValueError("No PLY paths provided.")
    first_vertices, faces = _load_vocaset_ply(ply_paths[0])
    vertices = [first_vertices]
    for path in ply_paths[1:]:
        vertices_i, faces_i = _load_vocaset_ply(path)
        if faces_i.shape != faces.shape or not np.array_equal(faces_i, faces):
            raise ValueError(f"Face topology mismatch in {path}")
        vertices.append(vertices_i)
    return np.stack(vertices).astype(np.float32), faces


def compute_target_num_frames(num_src_frames, src_fps, dst_fps):
    return max(1, int(round(num_src_frames / float(src_fps) * float(dst_fps))))


def compute_resample_src_positions(num_src, src_fps, dst_fps, target_num_frames=None):
    if num_src <= 0 or src_fps <= 0 or dst_fps <= 0:
        raise ValueError("Frame count and frame rates must be positive.")
    if target_num_frames is None:
        target_num_frames = compute_target_num_frames(num_src, src_fps, dst_fps)
    return np.clip(
        np.arange(target_num_frames, dtype=np.float64) / dst_fps * src_fps,
        0,
        num_src - 1,
    )


def _linear_indices_weights(src_positions, num_src):
    src_positions = np.asarray(src_positions, dtype=np.float64)
    idx0 = np.floor(src_positions).astype(np.int64)
    idx1 = np.clip(idx0 + 1, 0, num_src - 1)
    w1 = (src_positions - idx0).astype(np.float32)
    return idx0, idx1, 1.0 - w1, w1


def resample_vertices_linear(vertices, src_positions):
    idx0, idx1, w0, w1 = _linear_indices_weights(src_positions, vertices.shape[0])
    return (
        vertices[idx0] * w0.reshape(-1, 1, 1)
        + vertices[idx1] * w1.reshape(-1, 1, 1)
    ).astype(np.float32)

def _list_image_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def _load_hand_mask_pair(image_path, mask_path):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read occluder image: {image_path}")
    if mask is None:
        raise RuntimeError(f"Failed to read occluder mask: {mask_path}")
    if mask.shape != image_bgr.shape[:2]:
        raise ValueError(
            f"Occluder image/mask dimensions differ: {image_path}={image_bgr.shape[:2]}, "
            f"{mask_path}={mask.shape}"
        )
    if not np.any(mask > 0):
        raise ValueError(f"Occluder mask has no foreground pixels: {mask_path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), (mask.astype(np.float32) / 255.0)[..., None]


def _build_subject_hand_mask_pairs(image_subject_dir, mask_subject_dir):
    image_paths = _list_image_files(image_subject_dir)
    mask_paths = _list_image_files(mask_subject_dir)
    images = {p.name.lower(): p for p in image_paths}
    masks = {p.name.lower(): p for p in mask_paths}
    if set(images) != set(masks):
        missing_masks = sorted(set(images) - set(masks))
        missing_images = sorted(set(masks) - set(images))
        raise ValueError(
            f"Occluder image/mask filenames do not match for {image_subject_dir.name}. "
            f"Missing masks={missing_masks}; missing images={missing_images}"
        )
    if not images:
        raise FileNotFoundError(f"No occluder pairs found for {image_subject_dir.name}.")
    pairs = [(images[name], masks[name]) for name in sorted(images)]
    for image_path, mask_path in pairs:
        _load_hand_mask_pair(image_path, mask_path)
    return pairs


def validate_occluder_assets(occluders_root):
    root = Path(occluders_root)
    image_root = root / "images"
    mask_root = root / "masks"
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError(f"Expected images/ and masks/ under {root}")

    image_subjects = {p.name for p in image_root.iterdir() if p.is_dir()}
    mask_subjects = {p.name for p in mask_root.iterdir() if p.is_dir()}
    if image_subjects != mask_subjects:
        raise ValueError(
            f"Occluder subject sets differ. Images-only={sorted(image_subjects - mask_subjects)}; "
            f"masks-only={sorted(mask_subjects - image_subjects)}"
        )

    pairs_by_subject = {}
    for subject_id in sorted(image_subjects):
        pairs_by_subject[subject_id] = _build_subject_hand_mask_pairs(
            image_root / subject_id, mask_root / subject_id
        )
    total = sum(len(pairs) for pairs in pairs_by_subject.values())
    if total == 0:
        raise ValueError(f"No occluder assets found under {root}")
    return pairs_by_subject, total


def init_mediapipe_detector(model_asset_path):
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not os.path.isfile(model_asset_path):
        raise FileNotFoundError(f"MediaPipe model file not found: {model_asset_path}")
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_asset_path),
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)

_WORKER_MEDIAPIPE_DETECTOR = None
_MOUTH_LANDMARK_INDICES = sorted({i for edge in mp.solutions.face_mesh.FACEMESH_LIPS for i in edge})


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the 25 fps VOCASET-occl benchmark with temporally moving occluders."
    )
    parser.add_argument("--vocaset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--occluders-root",
        type=Path,
        default=REPO_ROOT / "datasets" / "vocaset_occl_assets",
    )
    parser.add_argument("--camera", type=str, default="26_C")
    parser.add_argument("--source-fps", type=float, default=60.0)
    parser.add_argument("--target-fps", type=float, default=25.0)
    parser.add_argument("--subjects", type=str, default=None)
    parser.add_argument("--max-sentences-per-subject", type=int, default=-1)
    parser.add_argument("--occlusion-min-fraction", type=float, default=0.5)
    parser.add_argument("--occlusion-max-fraction", type=float, default=1.0)
    parser.add_argument(
        "--mediapipe-model-path",
        type=Path,
        default=REPO_ROOT / "assets" / "face_landmarker.task",
    )
    parser.add_argument("--video-codec", type=str, default="libx264", choices=["libx264", "mp4v"])
    parser.add_argument("--ffmpeg-threads", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260303)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def stable_u32(text):
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & 0xFFFFFFFF


def parse_subjects(value):
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return [x.strip() for x in value.split(",") if x.strip()]



def _read_rgb_frame(path):
    frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise RuntimeError(f"Failed to read image frame: {path}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _collect_valid_pairs_only(image_paths, ply_paths):
    if len(image_paths) != len(ply_paths):
        raise ValueError(f"Expected equal image/ply counts, got {len(image_paths)} and {len(ply_paths)}")

    valid_img = []
    valid_ply = []
    skipped = 0
    for img_p, ply_p in zip(image_paths, ply_paths):
        if not img_p.exists() or img_p.stat().st_size == 0 or not ply_p.exists():
            skipped += 1
            continue
        valid_img.append(img_p)
        valid_ply.append(ply_p)
    if skipped > 0:
        print(f"[pairs] skipped invalid frame/mesh pairs: {skipped}")
    if not valid_img:
        raise RuntimeError("No valid frame/mesh pairs after filtering.")
    return valid_img, valid_ply


def load_waveform_16k(wav_path, target_sr=16000):
    waveform, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = waveform[:, 0]
    if int(sr) == int(target_sr):
        return mono.astype(np.float32), int(target_sr)

    from scipy.signal import resample_poly

    divisor = math.gcd(int(sr), int(target_sr))
    mono = resample_poly(mono, int(target_sr) // divisor, int(sr) // divisor)
    return mono.astype(np.float32), int(target_sr)


def write_resampled_video_streaming(
    image_paths,
    output_path,
    src_fps,
    dst_fps,
    occluded,
    rng,
    hand_rgb=None,
    hand_alpha=None,
    occlusion_min_fraction=0.5,
    occlusion_max_fraction=1.0,
    mediapipe_detector=None,
    video_codec="libx264",
    ffmpeg_threads=8,
):
    num_src = len(image_paths)
    target_num_frames = compute_target_num_frames(num_src, src_fps, dst_fps)
    src_positions = compute_resample_src_positions(
        num_src=num_src,
        src_fps=src_fps,
        dst_fps=dst_fps,
        target_num_frames=target_num_frames,
    )
    idx0, idx1, w0, w1 = _linear_indices_weights(src_positions, num_src)

    first_frame = _read_rgb_frame(image_paths[0])
    h, w = first_frame.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if str(video_codec) == "libx264":
        temp_video_path = output_path.with_suffix(".tmp_mp4v.mp4")
        write_path = temp_video_path
    else:
        temp_video_path = None
        write_path = output_path

    writer = cv2.VideoWriter(str(write_path), cv2.VideoWriter_fourcc(*"mp4v"), float(dst_fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {write_path}")

    occlusion_start = -1
    occlusion_end = -1
    hand_full = None
    alpha_full = None
    occlusion_dx = 0
    occlusion_dy = 0
    mouth_cover_min = -1.0
    occlusion_rel_dx = np.zeros(target_num_frames, dtype=np.int32)
    occlusion_rel_dy = np.zeros(target_num_frames, dtype=np.int32)
    if occluded:
        if hand_rgb is None or hand_alpha is None:
            raise ValueError("Occlusion requested but hand_rgb/hand_alpha are missing.")
        min_len = max(1, int(math.ceil(float(occlusion_min_fraction) * target_num_frames)))
        max_len = max(min_len, int(math.floor(float(occlusion_max_fraction) * target_num_frames)))
        max_len = min(max_len, target_num_frames)
        span_len = int(rng.integers(min_len, max_len + 1))
        occlusion_start = int(rng.integers(0, target_num_frames - span_len + 1))
        occlusion_end = occlusion_start + span_len

        hand_full = cv2.resize(hand_rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        alpha_full = cv2.resize(hand_alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        if alpha_full.ndim == 2:
            alpha_full = alpha_full[..., None]
        alpha_full = alpha_full.astype(np.float32)

    frame_cache = {}

    def _get_frame(src_idx):
        src_idx = int(src_idx)
        if src_idx in frame_cache:
            return frame_cache[src_idx]
        frame = _read_rgb_frame(image_paths[src_idx])
        frame_cache[src_idx] = frame
        if len(frame_cache) > 6:
            oldest = min(frame_cache.keys())
            del frame_cache[oldest]
        return frame

    def _shift_full_resolution(img, alpha, dx, dy):
        dx = int(dx)
        dy = int(dy)
        out_img = np.zeros_like(img)
        out_alpha = np.zeros_like(alpha)
        hh, ww = alpha.shape[:2]

        src_x0 = max(0, -dx)
        src_x1 = min(ww, ww - dx)
        dst_x0 = max(0, dx)
        dst_x1 = min(ww, ww + dx)

        src_y0 = max(0, -dy)
        src_y1 = min(hh, hh - dy)
        dst_y0 = max(0, dy)
        dst_y1 = min(hh, hh + dy)

        if src_x1 <= src_x0 or src_y1 <= src_y0:
            raise ValueError(f"Invalid occluder shift dx={dx} dy={dy} for image size {ww}x{hh}")

        out_img[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
        out_alpha[dst_y0:dst_y1, dst_x0:dst_x1] = alpha[src_y0:src_y1, src_x0:src_x1]
        return out_img, out_alpha

    if occluded:
        if mediapipe_detector is None:
            raise ValueError("Occlusion requires mediapipe_detector to align hand to the mouth.")

        alpha2d = alpha_full[..., 0] if alpha_full.ndim == 3 else alpha_full
        mask_thr = 0.2
        cover_min = 0.8

        ys, xs = np.where(alpha2d > float(mask_thr))
        if xs.size == 0:
            raise ValueError("Resized hand mask has no foreground pixels.")
        x0 = float(xs.min())
        x1 = float(xs.max())
        y0 = float(ys.min())
        y1 = float(ys.max())

        # Anchor around the upper part of the hand to avoid shifting it too high (full-face occlusion).
        hand_anchor_x = 0.5 * (x0 + x1)
        hand_anchor_y = y0 + 0.25 * (y1 - y0)

        def _compute_clean_frame_at(t):
            t = int(t)
            f0 = _get_frame(idx0[t]).astype(np.float32)
            f1 = _get_frame(idx1[t]).astype(np.float32)
            return np.clip(f0 * float(w0[t]) + f1 * float(w1[t]), 0.0, 255.0).astype(np.uint8)

        def _mouth_points_or_none(frame_rgb):
            hh, ww = frame_rgb.shape[:2]
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = mediapipe_detector.detect(mp_img)
            if not result.face_landmarks:
                return None
            lm = result.face_landmarks[0]
            mouth = np.asarray([[lm[i].x * ww, lm[i].y * hh] for i in _MOUTH_LANDMARK_INDICES], dtype=np.float32)
            center = mouth.mean(axis=0, keepdims=True)
            mouth = np.concatenate([mouth, center], axis=0)
            return np.rint(mouth).astype(np.int32)

        t0 = int(occlusion_start)
        t1 = int(occlusion_end - 1)
        if t1 < t0:
            raise ValueError(f"Invalid occlusion interval [{t0}, {t1}]")
        motion_len = int(t1 - t0 + 1)
        base_refs = [t0, int((t0 + t1) // 2), t1]

        mouth_cache = {}

        def _mouth_points_at_t(t):
            t = int(t)
            if t in mouth_cache:
                return mouth_cache[t]
            pts = _mouth_points_or_none(_compute_clean_frame_at(t))
            mouth_cache[t] = pts
            return pts

        t_refs = []
        mouth_sets = []
        selected = set()

        max_local_offset = min(24, max(4, motion_len // 4))
        local_offsets = [0]
        for off in range(1, max_local_offset + 1):
            local_offsets.extend([off, -off])

        for t_ref in base_refs:
            found = False
            for off in local_offsets:
                t_cand = int(t_ref + off)
                if t_cand < t0 or t_cand > t1:
                    continue
                if t_cand in selected:
                    continue
                mouth_pts = _mouth_points_at_t(t_cand)
                if mouth_pts is None:
                    continue
                selected.add(t_cand)
                t_refs.append(t_cand)
                mouth_sets.append(mouth_pts)
                found = True
                break
            if not found:
                continue

        if len(t_refs) < 3:
            probe_step = max(1, motion_len // 40)
            for t_cand in range(t0, t1 + 1, probe_step):
                if len(t_refs) >= 3:
                    break
                if t_cand in selected:
                    continue
                mouth_pts = _mouth_points_at_t(t_cand)
                if mouth_pts is None:
                    continue
                selected.add(t_cand)
                t_refs.append(int(t_cand))
                mouth_sets.append(mouth_pts)

        if not t_refs:
            raise RuntimeError(
                "MediaPipe failed to detect a face for mouth alignment in the occlusion interval "
                f"[{t0}, {t1}]."
            )

        order = np.argsort(np.asarray(t_refs, dtype=np.int32))
        t_refs = [int(t_refs[i]) for i in order]
        mouth_sets = [mouth_sets[i] for i in order]

        avg_center_x = float(np.mean([pts[-1, 0] for pts in mouth_sets]))
        avg_center_y = float(np.mean([pts[-1, 1] for pts in mouth_sets]))
        base_dx = int(round(avg_center_x - hand_anchor_x))
        base_dy = int(round(avg_center_y - hand_anchor_y))

        def _mouth_cover_for_shift(mouth_pts, dx, dy):
            mx = mouth_pts[:, 0].astype(np.int32)
            my = mouth_pts[:, 1].astype(np.int32)
            xs_src = mx - int(dx)
            ys_src = my - int(dy)
            in_bounds = (xs_src >= 0) & (xs_src < w) & (ys_src >= 0) & (ys_src < h)
            xs_clip = np.clip(xs_src, 0, w - 1)
            ys_clip = np.clip(ys_src, 0, h - 1)
            sampled = alpha2d[ys_clip, xs_clip]
            covered = (sampled > float(mask_thr)) & in_bounds
            return float(covered.sum()) / float(mouth_pts.shape[0])

        def _min_mouth_cover_for_shifts(dxs, dys):
            dxs = np.asarray(dxs, dtype=np.int32).reshape(-1)
            dys = np.asarray(dys, dtype=np.int32).reshape(-1)
            if dxs.shape != dys.shape:
                raise ValueError("dxs/dys shape mismatch for mouth-cover evaluation.")

            per_ref = []
            for mouth_pts in mouth_sets:
                mx = mouth_pts[:, 0].astype(np.int32)
                my = mouth_pts[:, 1].astype(np.int32)
                xs_src = mx[None, :] - dxs[:, None]
                ys_src = my[None, :] - dys[:, None]

                in_bounds = (xs_src >= 0) & (xs_src < w) & (ys_src >= 0) & (ys_src < h)
                xs_clip = np.clip(xs_src, 0, w - 1)
                ys_clip = np.clip(ys_src, 0, h - 1)

                sampled = alpha2d[ys_clip, xs_clip]
                covered = (sampled > float(mask_thr)) & in_bounds
                ratio = covered.sum(axis=1).astype(np.float32) / float(mouth_pts.shape[0])
                per_ref.append(ratio)

            return np.min(np.stack(per_ref, axis=0), axis=0)

        cover0 = float(_min_mouth_cover_for_shifts([0], [0])[0])
        best_dx = 0
        best_dy = 0
        best_cover = cover0

        if best_cover < float(cover_min):
            # Coarse search.
            coarse_radius = 250
            coarse_step = 10
            dx_vals = base_dx + np.arange(-coarse_radius, coarse_radius + 1, coarse_step, dtype=np.int32)
            dy_vals = base_dy + np.arange(-coarse_radius, coarse_radius + 1, coarse_step, dtype=np.int32)
            dx_grid, dy_grid = np.meshgrid(dx_vals, dy_vals, indexing="xy")
            dxs = dx_grid.reshape(-1)
            dys = dy_grid.reshape(-1)

            covers = _min_mouth_cover_for_shifts(dxs, dys)
            max_cover = float(covers.max())
            cand_idx = np.flatnonzero(covers >= (max_cover - 1e-6))
            if cand_idx.size == 0:
                raise RuntimeError("Failed to find any candidate mouth-cover shift.")
            if cand_idx.size == 1:
                pick = int(cand_idx[0])
            else:
                l1 = (np.abs(dxs[cand_idx]) + np.abs(dys[cand_idx])).astype(np.int64)
                pick = int(cand_idx[int(l1.argmin())])

            best_dx = int(dxs[pick])
            best_dy = int(dys[pick])
            best_cover = float(covers[pick])

            # Fine search around the best coarse shift.
            fine_radius = 30
            fine_step = 2
            dx_vals = best_dx + np.arange(-fine_radius, fine_radius + 1, fine_step, dtype=np.int32)
            dy_vals = best_dy + np.arange(-fine_radius, fine_radius + 1, fine_step, dtype=np.int32)
            dx_grid, dy_grid = np.meshgrid(dx_vals, dy_vals, indexing="xy")
            dxs = dx_grid.reshape(-1)
            dys = dy_grid.reshape(-1)

            covers = _min_mouth_cover_for_shifts(dxs, dys)
            max_cover = float(covers.max())
            cand_idx = np.flatnonzero(covers >= (max_cover - 1e-6))
            if cand_idx.size == 0:
                raise RuntimeError("Failed to find any fine candidate mouth-cover shift.")
            if cand_idx.size == 1:
                pick = int(cand_idx[0])
            else:
                l1 = (np.abs(dxs[cand_idx]) + np.abs(dys[cand_idx])).astype(np.int64)
                pick = int(cand_idx[int(l1.argmin())])

            best_dx = int(dxs[pick])
            best_dy = int(dys[pick])
            best_cover = float(covers[pick])

        if best_cover < float(cover_min):
            raise RuntimeError(
                f"Failed to align occluder to mouth with required coverage={cover_min:.2f}. "
                f"Best achieved min_coverage={best_cover:.3f} (dx={best_dx}, dy={best_dy})."
            )

        occlusion_dx = int(best_dx)
        occlusion_dy = int(best_dy)
        motion_len = int(occlusion_end - occlusion_start)
        if motion_len > 1:
            amp_x = max(1, min(12, int(round(0.010 * float(w)))))
            amp_y = max(1, min(10, int(round(0.008 * float(h)))))
            kernel = np.asarray([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
            kernel /= kernel.sum()

            noise_x = rng.standard_normal(motion_len).astype(np.float32)
            noise_y = rng.standard_normal(motion_len).astype(np.float32)
            smooth_x = np.convolve(noise_x, kernel, mode="same")
            smooth_y = np.convolve(noise_y, kernel, mode="same")

            max_abs_x = float(np.max(np.abs(smooth_x)))
            max_abs_y = float(np.max(np.abs(smooth_y)))
            if max_abs_x > 1e-6:
                smooth_x = smooth_x / max_abs_x
            if max_abs_y > 1e-6:
                smooth_y = smooth_y / max_abs_y

            base_rel_dx = np.rint(smooth_x * float(amp_x)).astype(np.int32)
            base_rel_dy = np.rint(smooth_y * float(amp_y)).astype(np.int32)
            ref_local_idx = [int(t - occlusion_start) for t in t_refs]

            chosen_rel_dx = np.zeros(motion_len, dtype=np.int32)
            chosen_rel_dy = np.zeros(motion_len, dtype=np.int32)
            best_motion_cover = -1.0
            for scale in (1.0, 0.75, 0.5, 0.25, 0.0):
                rel_dx = np.rint(base_rel_dx.astype(np.float32) * float(scale)).astype(np.int32)
                rel_dy = np.rint(base_rel_dy.astype(np.float32) * float(scale)).astype(np.int32)
                ref_covers = []
                for local_idx, mouth_pts in zip(ref_local_idx, mouth_sets):
                    abs_dx = int(best_dx + rel_dx[local_idx])
                    abs_dy = int(best_dy + rel_dy[local_idx])
                    ref_covers.append(_mouth_cover_for_shift(mouth_pts, abs_dx, abs_dy))
                min_ref_cover = float(np.min(np.asarray(ref_covers, dtype=np.float32)))
                if min_ref_cover > best_motion_cover:
                    best_motion_cover = min_ref_cover
                    chosen_rel_dx = rel_dx
                    chosen_rel_dy = rel_dy
                if min_ref_cover >= float(cover_min):
                    chosen_rel_dx = rel_dx
                    chosen_rel_dy = rel_dy
                    break

            if best_motion_cover < float(cover_min):
                chosen_rel_dx[:] = 0
                chosen_rel_dy[:] = 0

            occlusion_rel_dx[occlusion_start:occlusion_end] = chosen_rel_dx
            occlusion_rel_dy[occlusion_start:occlusion_end] = chosen_rel_dy

        final_ref_covers = []
        for t_ref, mouth_pts in zip(t_refs, mouth_sets):
            abs_dx = int(occlusion_dx + occlusion_rel_dx[t_ref])
            abs_dy = int(occlusion_dy + occlusion_rel_dy[t_ref])
            final_ref_covers.append(_mouth_cover_for_shift(mouth_pts, abs_dx, abs_dy))
        mouth_cover_min = float(np.min(np.asarray(final_ref_covers, dtype=np.float32)))
        if mouth_cover_min < float(cover_min):
            raise RuntimeError(
                f"Failed to keep mouth coverage after occlusion motion. "
                f"Required={cover_min:.2f}, achieved={mouth_cover_min:.3f}."
            )
        if occlusion_dx != 0 or occlusion_dy != 0:
            hand_full, alpha_full = _shift_full_resolution(hand_full, alpha_full, occlusion_dx, occlusion_dy)

    shifted_occluder_cache = {}
    if occluded:
        shifted_occluder_cache[(0, 0)] = (hand_full, alpha_full)

    for t in range(target_num_frames):
        f0 = _get_frame(idx0[t]).astype(np.float32)
        f1 = _get_frame(idx1[t]).astype(np.float32)
        clean_frame = np.clip(f0 * float(w0[t]) + f1 * float(w1[t]), 0.0, 255.0).astype(np.uint8)

        frame = clean_frame.astype(np.float32)

        if occluded and occlusion_start <= t < occlusion_end:
            rel_dx = int(occlusion_rel_dx[t])
            rel_dy = int(occlusion_rel_dy[t])
            shift_key = (rel_dx, rel_dy)
            if shift_key in shifted_occluder_cache:
                hand_t, alpha_t = shifted_occluder_cache[shift_key]
            else:
                hand_t, alpha_t = _shift_full_resolution(hand_full, alpha_full, rel_dx, rel_dy)
                shifted_occluder_cache[shift_key] = (hand_t, alpha_t)
            frame = np.clip(hand_t * alpha_t + frame * (1.0 - alpha_t), 0.0, 255.0)

        writer.write(cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR))

    writer.release()

    if str(video_codec) == "libx264":
        if int(ffmpeg_threads) <= 0:
            raise ValueError(f"ffmpeg_threads must be > 0, got {ffmpeg_threads}")
        ffmpeg_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(temp_video_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            str(int(ffmpeg_threads)),
            str(output_path),
        ]
        subprocess.run(ffmpeg_cmd, check=True)
        os.remove(temp_video_path)

    motion_max_dx = 0
    motion_max_dy = 0
    motion_unique_shifts = 0
    if occluded and occlusion_start >= 0 and occlusion_end > occlusion_start:
        rel_dx_slice = occlusion_rel_dx[occlusion_start:occlusion_end]
        rel_dy_slice = occlusion_rel_dy[occlusion_start:occlusion_end]
        motion_max_dx = int(np.max(np.abs(rel_dx_slice)))
        motion_max_dy = int(np.max(np.abs(rel_dy_slice)))
        shifts = np.stack([rel_dx_slice, rel_dy_slice], axis=1)
        motion_unique_shifts = int(np.unique(shifts, axis=0).shape[0])

    return (
        target_num_frames,
        src_positions,
        occlusion_start,
        occlusion_end,
        occlusion_dx,
        occlusion_dy,
        mouth_cover_min,
        motion_max_dx,
        motion_max_dy,
        motion_unique_shifts,
    )


def _init_worker(mediapipe_model_path):
    global _WORKER_MEDIAPIPE_DETECTOR
    _WORKER_MEDIAPIPE_DETECTOR = init_mediapipe_detector(str(mediapipe_model_path))


def _process_sample_task(task):
    global _WORKER_MEDIAPIPE_DETECTOR
    if _WORKER_MEDIAPIPE_DETECTOR is None:
        raise RuntimeError("Worker MediaPipe detector is not initialized.")

    subject_id = str(task["subject_id"])
    sentence_id = str(task["sentence_id"])
    sample_dir = Path(task["sample_dir"])
    sample_dir.mkdir(parents=True, exist_ok=True)

    video_out = sample_dir / f"{sentence_id}.{task['camera']}.mp4"
    wav_out = sample_dir / f"{sentence_id}.wav"
    mesh_out = sample_dir / f"{sentence_id}.meshes.npz"
    meta_out = sample_dir / "meta.json"

    if (
        (not bool(task["overwrite"]))
        and video_out.exists()
        and wav_out.exists()
        and mesh_out.exists()
        and meta_out.exists()
    ):
        with open(meta_out) as f:
            meta = json.load(f)
        return {
            "status": "skipped",
            "subject_id": subject_id,
            "sentence_id": sentence_id,
            "meta": meta,
        }

    t_sample = time.perf_counter()

    image_paths = [Path(p) for p in task["image_paths"]]
    ply_paths = [Path(p) for p in task["ply_paths"]]
    wav_path = Path(task["wav_path"])
    valid_img_paths, valid_ply_paths = _collect_valid_pairs_only(image_paths, ply_paths)
    vertices_30, faces = load_ply_sequence(valid_ply_paths)

    source_fps = float(task["source_fps"])
    target_fps = float(task["target_fps"])
    target_num_frames = compute_target_num_frames(len(valid_img_paths), source_fps, target_fps)
    src_positions = compute_resample_src_positions(
        num_src=len(valid_img_paths),
        src_fps=source_fps,
        dst_fps=target_fps,
        target_num_frames=target_num_frames,
    )
    vertices_25 = resample_vertices_linear(vertices_30, src_positions=src_positions)

    sample_rng = np.random.default_rng(int(task["sample_seed"]))
    occluded = bool(task["occluded"])
    occlusion_image = str(task["occlusion_image"])
    occlusion_mask = str(task["occlusion_mask"])
    if occluded:
        hand_rgb, hand_alpha = _load_hand_mask_pair(Path(occlusion_image), Path(occlusion_mask))
    else:
        hand_rgb = None
        hand_alpha = None

    try:
        (
            target_num_frames_check,
            src_positions_video,
            occlusion_start,
            occlusion_end,
            occlusion_dx,
            occlusion_dy,
            mouth_cover_min,
            motion_max_dx,
            motion_max_dy,
            motion_unique_shifts,
        ) = write_resampled_video_streaming(
            image_paths=valid_img_paths,
            output_path=video_out,
            src_fps=source_fps,
            dst_fps=target_fps,
            occluded=occluded,
            rng=sample_rng,
            hand_rgb=hand_rgb,
            hand_alpha=hand_alpha,
            occlusion_min_fraction=float(task["occlusion_min_fraction"]),
            occlusion_max_fraction=float(task["occlusion_max_fraction"]),
            mediapipe_detector=_WORKER_MEDIAPIPE_DETECTOR,
            video_codec=str(task["video_codec"]),
            ffmpeg_threads=int(task["ffmpeg_threads"]),
        )
    except Exception as e:
        raise RuntimeError(f"[{subject_id}/{sentence_id}] {e}") from e
    if int(target_num_frames_check) != int(target_num_frames):
        raise ValueError(
            f"Mismatch target frame count between mesh and video paths: "
            f"mesh_target={target_num_frames} video_target={target_num_frames_check}"
        )
    if src_positions_video.shape != src_positions.shape or not np.allclose(src_positions_video, src_positions):
        raise ValueError("Video and mesh source positions mismatch.")

    waveform_16k, wav_sr = load_waveform_16k(wav_path, target_sr=16000)
    sf.write(str(wav_out), waveform_16k, wav_sr)
    np.savez_compressed(
        str(mesh_out),
        vertices=vertices_25.astype(np.float32),
        faces=faces.astype(np.int64),
        src_positions=np.asarray(src_positions, dtype=np.float32),
        source_fps=np.float32(source_fps),
        target_fps=np.float32(target_fps),
        occluded=np.uint8(1 if occluded else 0),
        occlusion_start=np.int32(occlusion_start),
        occlusion_end=np.int32(occlusion_end - 1 if occlusion_end > 0 else -1),
        occlusion_dx=np.int32(occlusion_dx),
        occlusion_dy=np.int32(occlusion_dy),
        occlusion_mouth_cover_min=np.float32(mouth_cover_min),
        occlusion_motion_max_dx=np.int32(motion_max_dx),
        occlusion_motion_max_dy=np.int32(motion_max_dy),
        occlusion_motion_unique_shifts=np.int32(motion_unique_shifts),
    )

    meta = {
        "subject_id": subject_id,
        "sentence_id": sentence_id,
        "num_frames_25fps": int(target_num_frames),
        "occlusion_start": int(occlusion_start),
        "occlusion_end": int(occlusion_end - 1),
        "occlusion_image": str(task["occlusion_image_relative"]),
        "occlusion_mask": str(task["occlusion_mask_relative"]),
        "video_path": str(task["video_path_relative"]),
        "wav_path": str(task["wav_path_relative"]),
        "mesh_npz_path": str(task["mesh_npz_path_relative"]),
    }
    with open(meta_out, "w") as f:
        json.dump(meta, f, indent=2)

    return {
        "status": "done",
        "subject_id": subject_id,
        "sentence_id": sentence_id,
        "meta": meta,
        "elapsed_sec": float(time.perf_counter() - t_sample),
    }


def main():
    args = parse_args()
    root = args.vocaset_root.resolve()
    output_dir = args.output_dir.resolve()
    occluders_root = args.occluders_root.resolve()
    mediapipe_model_path = args.mediapipe_model_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not root.is_dir():
        raise FileNotFoundError(f"VOCASET root not found: {root}")
    if not mediapipe_model_path.is_file():
        raise FileNotFoundError(f"MediaPipe model not found: {mediapipe_model_path}")
    if not 0.0 < args.occlusion_min_fraction <= args.occlusion_max_fraction <= 1.0:
        raise ValueError("Occlusion fractions must satisfy 0 < min <= max <= 1.")

    all_occluder_pairs, asset_count = validate_occluder_assets(occluders_root)
    print(f"Validated occluder assets: {asset_count} image/mask pairs")

    samples = collect_vocaset_samples(
        str(root),
        camera_name=str(args.camera),
        subject_ids=parse_subjects(args.subjects),
        max_sentences_per_subject=int(args.max_sentences_per_subject),
    )
    samples = sorted(samples, key=lambda x: (x.subject_id, x.sentence_id))
    print(f"Collected samples: {len(samples)} (all will be occluded)")

    subject_ids = sorted({sample.subject_id for sample in samples})
    missing_subjects = sorted(set(subject_ids) - set(all_occluder_pairs))
    if missing_subjects:
        raise FileNotFoundError(f"No occluder assets for VOCASET subjects: {missing_subjects}")
    subject_occluder_pairs = {
        subject_id: all_occluder_pairs[subject_id] for subject_id in subject_ids
    }
    for subject_id, pairs in subject_occluder_pairs.items():
        print(f"[occluders] {subject_id}: pairs={len(pairs)}")

    tasks = []
    for sample in samples:
        sample_seed = int(args.seed) + stable_u32(f"{sample.subject_id}/{sample.sentence_id}")
        pairs = subject_occluder_pairs[sample.subject_id]
        sample_rng = np.random.default_rng(sample_seed)
        image_path, mask_path = pairs[int(sample_rng.integers(0, len(pairs)))]
        sample_dir = output_dir / sample.subject_id / sample.sentence_id
        video_name = f"{sample.sentence_id}.{args.camera}.mp4"

        tasks.append(
            {
                "subject_id": sample.subject_id,
                "sentence_id": sample.sentence_id,
                "image_paths": [str(p) for p in sample.image_paths],
                "ply_paths": [str(p) for p in sample.ply_paths],
                "wav_path": str(sample.wav_path),
                "camera": str(args.camera),
                "source_fps": float(args.source_fps),
                "target_fps": float(args.target_fps),
                "sample_seed": int(sample_seed),
                "occluded": True,
                "occlusion_image": str(image_path),
                "occlusion_mask": str(mask_path),
                "occlusion_image_relative": image_path.relative_to(occluders_root).as_posix(),
                "occlusion_mask_relative": mask_path.relative_to(occluders_root).as_posix(),
                "video_path_relative": (Path(sample.subject_id) / sample.sentence_id / video_name).as_posix(),
                "wav_path_relative": (
                    Path(sample.subject_id) / sample.sentence_id / f"{sample.sentence_id}.wav"
                ).as_posix(),
                "mesh_npz_path_relative": (
                    Path(sample.subject_id) / sample.sentence_id / f"{sample.sentence_id}.meshes.npz"
                ).as_posix(),
                "occlusion_min_fraction": float(args.occlusion_min_fraction),
                "occlusion_max_fraction": float(args.occlusion_max_fraction),
                "video_codec": str(args.video_codec),
                "ffmpeg_threads": int(args.ffmpeg_threads),
                "overwrite": bool(args.overwrite),
                "sample_dir": str(sample_dir),
            }
        )

    index_rows = []
    n_done = 0
    n_skip = 0
    t_global = time.perf_counter()
    num_workers = int(args.num_workers)
    if num_workers <= 0:
        raise ValueError(f"--num-workers must be > 0, got {num_workers}")

    if num_workers == 1:
        _init_worker(str(mediapipe_model_path))
        for task in tasks:
            result = _process_sample_task(task)
            index_rows.append(result["meta"])
            if result["status"] == "skipped":
                n_skip += 1
                print(f"[skip] {result['subject_id']}/{result['sentence_id']}")
            else:
                n_done += 1
                print(
                    f"[done] {result['subject_id']}/{result['sentence_id']} "
                    f"frames25={result['meta']['num_frames_25fps']} "
                    f"time={result['elapsed_sec']:.2f}s"
                )
    else:
        print(f"Running with process workers: {num_workers}")
        with cf.ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(str(mediapipe_model_path),),
        ) as ex:
            futures = [ex.submit(_process_sample_task, task) for task in tasks]
            for fut in cf.as_completed(futures):
                result = fut.result()
                index_rows.append(result["meta"])
                if result["status"] == "skipped":
                    n_skip += 1
                    print(f"[skip] {result['subject_id']}/{result['sentence_id']}")
                else:
                    n_done += 1
                    print(
                        f"[done] {result['subject_id']}/{result['sentence_id']} "
                        f"frames25={result['meta']['num_frames_25fps']} "
                        f"time={result['elapsed_sec']:.2f}s"
                    )

    index_path = output_dir / "index.json"
    index_rows = sorted(index_rows, key=lambda x: (x["subject_id"], x["sentence_id"]))
    with open(index_path, "w") as f:
        json.dump(index_rows, f, indent=2)

    print(
        f"Finished preprocessing. written={n_done}, skipped={n_skip}, "
        f"total={len(samples)}, elapsed={time.perf_counter() - t_global:.2f}s"
    )
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
