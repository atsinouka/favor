import argparse
import os
import subprocess

import cv2
import numpy as np
import torch
from skimage.transform import estimate_transform, warp

from src.favor_encoder import FavorEncoder, MODALITY_MODES, load_favor_encoder
from src.FLAME.FLAME import FLAME
from src.renderer.renderer import Renderer
from utils.mediapipe_utils import run_mediapipe


SAMPLE_RATE = 16000
FPS = 25            # FAVOR operates at 25 fps
CHUNK_SIZE = 25     # frames processed jointly by the temporal model
IMAGE_SIZE = 224


def load_audio(path):
    """Decode the audio track of any audio/video file to 16 kHz mono float32 with ffmpeg."""
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(SAMPLE_RATE), '-']
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_frames_25fps(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'Error opening video file {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    # nearest-frame resampling to 25 fps
    num_out = max(1, int(round(len(frames) / fps * FPS)))
    src_idx = np.clip(np.round(np.arange(num_out) / FPS * fps).astype(np.int64), 0, len(frames) - 1)
    return [frames[i] for i in src_idx]


def smoothed_crop_transforms(frames, scale=1.6, smooth_alpha=0.2):
    """One similarity transform per frame from mediapipe landmarks, with the face box smoothed over time."""
    h, w = frames[0].shape[:2]
    bboxes = np.full((len(frames), 4), np.nan, dtype=np.float32)
    for i, frame in enumerate(frames):
        kpt = run_mediapipe(frame)
        if kpt is not None:
            kpt = kpt[:, :2]
            bboxes[i] = [kpt[:, 0].min(), kpt[:, 1].min(), kpt[:, 0].max(), kpt[:, 1].max()]

    valid = ~np.isnan(bboxes).any(axis=1)
    if not valid.any():
        raise RuntimeError('Mediapipe did not detect a face in any frame.')
    for k in range(4):   # interpolate frames without detection
        bboxes[:, k] = np.interp(np.arange(len(frames)), np.where(valid)[0], bboxes[valid, k])

    centers = np.stack([(bboxes[:, 0] + bboxes[:, 2]) / 2, (bboxes[:, 1] + bboxes[:, 3]) / 2], axis=1)
    sizes = np.maximum(((bboxes[:, 2] - bboxes[:, 0]) + (bboxes[:, 3] - bboxes[:, 1])) / 2, 10.0)
    for i in range(1, len(frames)):
        centers[i] = smooth_alpha * centers[i] + (1 - smooth_alpha) * centers[i - 1]
        sizes[i] = smooth_alpha * sizes[i] + (1 - smooth_alpha) * sizes[i - 1]

    tforms = []
    for (cx, cy), s in zip(centers, sizes):
        size = int(np.clip(s, 10.0, max(h, w) * 2.0) * scale)
        src_pts = np.array([[cx - size / 2, cy - size / 2], [cx - size / 2, cy + size / 2], [cx + size / 2, cy - size / 2]])
        dst_pts = np.array([[0, 0], [0, IMAGE_SIZE - 1], [IMAGE_SIZE - 1, 0]])
        tforms.append(estimate_transform('similarity', src_pts, dst_pts))
    return tforms


def audio_chunk(wav, start, end):
    """Audio samples aligned with frames [start, end), zero-padded, normalized per chunk."""
    s, e = int(round(start / FPS * SAMPLE_RATE)), int(round(end / FPS * SAMPLE_RATE))
    chunk = wav[s:e]
    chunk = np.pad(chunk, (0, (e - s) - len(chunk)))
    chunk = (chunk - chunk.mean()) / np.sqrt(chunk.var() + 1e-7)
    return torch.from_numpy(chunk.astype(np.float32)).unsqueeze(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--input_path', type=str, default='samples/dafoe.mp4', help='Path to the input video (with audio)')
    parser.add_argument('--audio_path', type=str, default=None, help='Optional separate audio file (default: audio track of the input video)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run the model on')
    parser.add_argument('--checkpoint', type=str, default='pretrained_models/favor.pt', help='Path to the checkpoint')
    parser.add_argument('--modality', type=str, default='av', choices=list(MODALITY_MODES), help='Use audio+video (av), video only or audio only')
    parser.add_argument('--crop', action=argparse.BooleanOptionalAction, default=True,
                        help='Crop the face using MediaPipe (enabled by default)')
    parser.add_argument('--out_path', type=str, default='output', help='Path to save the output (will be created if not exists)')
    parser.add_argument('--render_orig', action=argparse.BooleanOptionalAction, default=True,
                        help='Render at the original video size (enabled by default)')

    args = parser.parse_args()

    # ----------------------- initialize model ----------------------- #
    favor_encoder = FavorEncoder()  # wav2vec 2.0 is loaded from assets/wav2vec2/
    load_favor_encoder(favor_encoder, torch.load(args.checkpoint, map_location='cpu'))
    favor_encoder = favor_encoder.to(args.device).eval()

    flame = FLAME().to(args.device)
    renderer = Renderer().to(args.device)

    # ----------------------- load inputs ----------------------- #
    frames = load_frames_25fps(args.input_path)
    wav = load_audio(args.audio_path or args.input_path)
    video_height, video_width = frames[0].shape[:2]

    if args.crop:
        tforms = smoothed_crop_transforms(frames)
        cropped = [warp(f, t.inverse, output_shape=(IMAGE_SIZE, IMAGE_SIZE), preserve_range=True).astype(np.uint8)
                   for f, t in zip(frames, tforms)]
    else:
        cropped = [cv2.resize(f, (IMAGE_SIZE, IMAGE_SIZE)) for f in frames]
    cropped = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in cropped])
    images = torch.from_numpy(cropped).permute(0, 3, 1, 2).float() / 255.0

    # ----------------------- run FAVOR ----------------------- #
    modality_mode = torch.tensor([MODALITY_MODES[args.modality]], device=args.device)
    out_frames = []
    with torch.no_grad():
        for start in range(0, len(frames), CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, len(frames))
            img = images[start:end].to(args.device)
            waveform = audio_chunk(wav, start, end).to(args.device)

            outputs = favor_encoder(img, waveform, B=1, output_len=end - start, modality_mode=modality_mode)
            flame_output = flame.forward(outputs)
            rendered = renderer.forward(flame_output['vertices'], outputs['cam'],
                                        landmarks_fan=flame_output['landmarks_fan'],
                                        landmarks_mp=flame_output['landmarks_mp'])['rendered_img']
            rendered = (rendered.permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)

            for i, t in enumerate(range(start, end)):
                if args.render_orig:
                    if args.crop:
                        render_orig = warp(rendered[i], tforms[t], output_shape=(video_height, video_width), preserve_range=True).astype(np.uint8)
                    else:
                        render_orig = cv2.resize(rendered[i], (video_width, video_height))
                    full_image = cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB)
                    grid = np.concatenate([full_image, render_orig], axis=1)
                else:
                    grid = np.concatenate([cropped[t], rendered[i]], axis=1)
                out_frames.append(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    # ----------------------- save video (+ audio) ----------------------- #
    os.makedirs(args.out_path, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.input_path))[0]
    out_file = os.path.join(args.out_path, f'{name}_{args.modality}.mp4')
    silent_file = os.path.join(args.out_path, f'{name}_{args.modality}_noaudio.mp4')

    h, w = out_frames[0].shape[:2]
    cap_out = cv2.VideoWriter(silent_file, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))
    for f in out_frames:
        cap_out.write(f)
    cap_out.release()

    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', silent_file, '-i', args.audio_path or args.input_path,
                    '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                    '-shortest', out_file], check=True)
    os.remove(silent_file)
    print(f'Saved {out_file}')
