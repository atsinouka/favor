"""Check the local files needed by the documented FAVOR commands."""

import argparse
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['demo', 'train', 'pretrain'], default='demo')
    parser.add_argument('--config', type=Path, help='Training config; defaults to the config for --mode.')
    parser.add_argument('--check-media', action='store_true',
                        help='Also check the first clip of every configured split for 25 fps video and 16 kHz audio.')
    args = parser.parse_args()
    missing = []

    def require(relative):
        path = ROOT / relative
        if path.is_file() and path.stat().st_size > 0:
            print(f'OK      {relative}')
            return True
        detail = f' (broken symlink to {path.readlink()})' if path.is_symlink() and not path.exists() else ''
        print(f'MISSING {relative}{detail}')
        missing.append(str(relative))
        return False

    for path in [
        'assets/FLAME2020/generic_model.pkl',
        'assets/landmark_embedding.npy',
        'assets/l_eyelid.npy',
        'assets/r_eyelid.npy',
        'assets/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz',
        'assets/head_template.obj',
        'assets/FLAME_masks/FLAME_masks.pkl',
    ]:
        require(path)

    if args.mode == 'demo':
        require('pretrained_models/favor.pt')
        require('assets/face_landmarker.task')
        require('assets/wav2vec2/wav2vec2_fairseq_base_ls960_asr_ls960.pth')
        if shutil.which('ffmpeg') is None:
            print('MISSING ffmpeg executable')
            missing.append('ffmpeg')
    else:
        from omegaconf import OmegaConf

        config_path = args.config or ROOT / 'configs' / f'config_{args.mode}.yaml'
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        config = OmegaConf.load(config_path)
        if config.resume:
            require(config.resume)
        if args.mode == 'train':
            require(config.resume_generator)
            require('assets/FLAME_masks/FLAME_masks_triangles.npy')
            require('assets/wav2vec2/wav2vec2_fairseq_base_ls960_asr_ls960.pth')
            require('assets/LRS3_V_WER32.3/model.pth')
            require('assets/LRS3_V_WER32.3/model.json')
            print('NOTE    VGG16 ImageNet weights are downloaded by torchvision on first use unless already cached.')
        else:
            require('assets/mica.tar')

        for phase in ['train', 'val']:
            for dataset in config.dataset[phase]:
                if require(dataset.lists_path):
                    with (ROOT / dataset.lists_path).open() as stream:
                        entries = json.load(stream)
                    if not entries.get(dataset.split):
                        label = f'{dataset.lists_path}: nonempty {dataset.split!r} split'
                        print(f'MISSING {label}')
                        missing.append(label)
                    elif args.check_media:
                        from decord import VideoReader, cpu
                        import soundfile as sf

                        sample = entries[dataset.split][0]
                        paths = ['source_path', 'wav_path', 'fan_landmarks_path', 'mediapipe_landmarks_path']
                        available = [require(sample[key]) for key in paths]
                        if all(available):
                            video = VideoReader(str(ROOT / sample['source_path']), ctx=cpu(0), num_threads=1)
                            fps = float(video.get_avg_fps())
                            del video
                            rate = sf.info(str(ROOT / sample['wav_path'])).samplerate
                            label = f'{dataset.name}/{dataset.split}: {fps:.3f} fps, {rate} Hz'
                            if abs(fps - 25.0) > 0.01 or rate != 16000:
                                print(f'INVALID {label}; convert to 25 fps / 16000 Hz and regenerate landmarks.')
                                missing.append(label)
                            else:
                                print(f'OK      {label}')

        if float(config.dataset.occlusion_prob) > 0:
            if not config.dataset.occluders_root:
                print('MISSING dataset.occluders_root')
                missing.append('dataset.occluders_root')
            else:
                import sys
                sys.path.insert(0, str(ROOT))
                from datasets.occlusions import OCCLUDER_DIRS
                occluders_root = Path(config.dataset.occluders_root)
                for category, candidates in OCCLUDER_DIRS.items():
                    for directories in candidates:
                        paths = [ROOT / occluders_root / directory for directory in directories]
                        if all(path.is_dir() and any(item.is_file() for item in path.iterdir()) for path in paths):
                            print(f'OK      {category}: ' + ', '.join(f'{occluders_root / d}/' for d in directories))
                            break
                    else:
                        names = ' or '.join(' + '.join(f'{d}/' for d in directories) for directories in candidates)
                        print(f'MISSING {category} occluders in {occluders_root}/: {names} (nonempty directories required)')
                        missing.append(f'{category} occluders')

    if missing:
        raise SystemExit(f'Asset check failed: {len(missing)} missing or invalid requirement(s).')
    print(f'Asset presence check passed for {args.mode}.')


if __name__ == '__main__':
    main()
