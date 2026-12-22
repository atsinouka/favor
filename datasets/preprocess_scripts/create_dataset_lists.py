"""Create the dataset lists used by FAVOR training (datasets/lists/<dataset>_lists.json).

Run it once per dataset after the videos, 16 kHz WAV files and landmarks are prepared. Every WAV and
landmark file must mirror the relative path of its video, which is the layout produced by
apply_mediapipe_to_dataset.py and apply_fan_to_dataset.py, e.g. for LRS3:

    VIDEOS/trainval/<speaker>/<clip>.mp4
    WAVS/trainval/<speaker>/<clip>.wav
    MEDIAPIPE/trainval/<speaker>/<clip>.npz
    FAN/trainval/<speaker>/<clip>.npz

Splits follow the paper setup:
    lrs3        train: trainval/, test: test/ (pretrain/ is not used)
    mead        val and test: the speakers below, train: all other speakers
    celebvtext  val: the clips in splits/celebvtext_val.txt, train: all other clips
    vico        train: all clips

Example:
    python datasets/preprocess_scripts/create_dataset_lists.py --dataset lrs3 \
        --videos PATH_TO_VIDEOS --wavs PATH_TO_WAVS \
        --mediapipe PATH_TO_MEDIAPIPE_LANDMARKS --fan PATH_TO_FAN_LANDMARKS
"""
import argparse
import json
import os
import re
from collections import Counter

VIDEO_EXTENSIONS = ('.mp4',)
MEAD_VAL_SPEAKERS = {'M013', 'M023', 'M042', 'W018', 'W028'}
MEAD_TEST_SPEAKERS = {'M005', 'M022', 'M028', 'W029', 'W033'}
CELEBVTEXT_VAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits', 'celebvtext_val.txt')


def find_videos(root):
    videos = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.lower().endswith(VIDEO_EXTENSIONS):
                videos.append(os.path.relpath(os.path.join(dirpath, fname), root))
    return sorted(videos)


def mead_speaker(rel_path):
    match = re.search(r'(?:^|[/_])([MW]\d{3})(?=[/_])', rel_path)
    if match is None:
        raise ValueError(f'Cannot find a MEAD speaker id (e.g. M003) in {rel_path}')
    return match.group(1)


def assign_split(dataset, rel_path, celebvtext_val):
    """Return (split, subject_id) for a video, or (None, None) to leave it out."""
    stem = os.path.splitext(os.path.basename(rel_path))[0]
    if dataset == 'lrs3':
        parts = rel_path.split(os.sep)
        split = {'trainval': 'train', 'test': 'test'}.get(parts[0])
        return split, parts[-2] if len(parts) > 1 else stem
    if dataset == 'mead':
        speaker = mead_speaker(rel_path)
        if speaker in MEAD_VAL_SPEAKERS:
            return 'val', speaker
        if speaker in MEAD_TEST_SPEAKERS:
            return 'test', speaker
        return 'train', speaker
    if dataset == 'celebvtext':
        return ('val' if stem in celebvtext_val else 'train'), None
    return 'train', None  # vico


def video_fps(path):
    import cv2
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return fps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, choices=['lrs3', 'mead', 'celebvtext', 'vico'])
    parser.add_argument('--videos', required=True, help='Root folder of the 25 fps videos')
    parser.add_argument('--wavs', required=True, help='Root folder of the 16 kHz WAV files')
    parser.add_argument('--mediapipe', required=True, help='Root folder of the MediaPipe landmarks')
    parser.add_argument('--fan', required=True, help='Root folder of the FAN landmarks')
    parser.add_argument('--output', default=None, help='Output JSON (default: datasets/lists/<dataset>_lists.json)')
    parser.add_argument('--skip_wrong_fps', action='store_true',
                        help='Leave out videos that are not 25 fps (slower: opens every video)')
    args = parser.parse_args()

    output = args.output or os.path.join('datasets', 'lists', f'{args.dataset}_lists.json')
    celebvtext_val = set()
    if args.dataset == 'celebvtext':
        with open(CELEBVTEXT_VAL_FILE) as f:
            celebvtext_val = {line.strip() for line in f if line.strip()}

    roots = {key: os.path.abspath(getattr(args, key)) for key in ('videos', 'wavs', 'mediapipe', 'fan')}
    videos = find_videos(roots['videos'])
    if not videos:
        raise SystemExit(f'No .mp4 videos found under {roots["videos"]}')

    lists, skipped, subject_ids = {}, Counter(), {}
    for rel_path in videos:
        split, subject_id = assign_split(args.dataset, rel_path, celebvtext_val)
        if split is None:
            skipped['not in a split'] += 1
            continue
        base = os.path.splitext(rel_path)[0]
        entry = {
            'source_path': os.path.join(roots['videos'], rel_path),
            'wav_path': os.path.join(roots['wavs'], base + '.wav'),
            'mediapipe_landmarks_path': os.path.join(roots['mediapipe'], base + '.npz'),
            'fan_landmarks_path': os.path.join(roots['fan'], base + '.npz'),
            'is_video': True,
        }
        missing = [key for key in ('wav_path', 'mediapipe_landmarks_path', 'fan_landmarks_path')
                   if not os.path.isfile(entry[key])]
        if missing:
            skipped['missing ' + ', '.join(m.replace('_path', '') for m in missing)] += 1
            continue
        if args.skip_wrong_fps and abs(video_fps(entry['source_path']) - 25) > 0.01:
            skipped['not 25 fps'] += 1
            continue
        if subject_id is None:  # one id per clip for datasets without speaker labels
            subject_id = f'{args.dataset}_subject_{subject_ids.setdefault(rel_path, len(subject_ids)):06d}'
        entry['subject_id'] = subject_id
        lists.setdefault(split, []).append(entry)

    if args.dataset == 'celebvtext':
        found = {os.path.splitext(os.path.basename(e['source_path']))[0] for e in lists.get('val', [])}
        if len(found) < len(celebvtext_val):
            print(f'Warning: {len(celebvtext_val) - len(found)} of the {len(celebvtext_val)} CelebV-Text '
                  f'validation clips were not found.')

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w') as f:
        json.dump(lists, f, indent=1)
    print(f'Wrote {output}: ' + ', '.join(f'{split} {len(items)}' for split, items in lists.items()))
    for reason, count in skipped.items():
        print(f'  left out {count} videos: {reason}')


if __name__ == '__main__':
    main()
