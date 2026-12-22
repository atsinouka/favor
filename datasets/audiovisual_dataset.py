import random

import albumentations as A
import cv2
import numpy as np
import soundfile as sf
import torch.utils.data
from decord import VideoReader, cpu

from .occlusions import augment_occluder, generate_curved_occlusion_plan, get_occl_cache, occlude_images
from .utils import apply_tform_to_landmarks, create_mask, estimate_crop_transform, estimate_norm, mediapipe_indices

def batch_mica(fan_landmarks, images, output_size=112):
    """Create the ArcFace-aligned crops consumed by MICA."""
    crops = []
    for landmarks, image in zip(fan_landmarks, images):
        landmarks5 = landmarks[[36, 45, 32, 48, 54]].copy()
        landmarks5[0] = (landmarks[36] + landmarks[39]) / 2
        landmarks5[1] = (landmarks[42] + landmarks[45]) / 2
        transform = estimate_norm(landmarks5, output_size)
        crop = cv2.warpAffine(
            image.astype(np.float32) / 255.0,
            transform,
            (output_size, output_size),
            borderValue=0.0,
        )
        crops.append(torch.from_numpy(crop.transpose(2, 0, 1)).float())
    return torch.stack(crops)



class InvalidMediaFormatError(ValueError):
    """Raised when a sample does not match the required audio-video format."""


class AudioVisualDataset(torch.utils.data.Dataset):
    """Talking-face clips (25 fps video + 16 kHz audio) with precomputed FAN and mediapipe landmarks.

    Each entry of `data_dictionary` contains: source_path (video), wav_path, fan_landmarks_path, mediapipe_landmarks_path, subject_id.
    Landmark files are .npz with 'landmarks' [N, L, 2(+)] (pixel coordinates) and 'mask' [N] (1 if detected),
    optionally 'scores' for FAN.
    """
    def __init__(self, data_dictionary, image_size=224, do_apply_augmentations=False, crop_scale_range=[1.2, 1.8],
                 segment_size=25, maximum_num_frames=300, occlusion_prob=0.0, occluders_root=None,
                 return_mica_image=False):

        self.data_dictionary = data_dictionary
        self.do_apply_augmentations = do_apply_augmentations
        self.crop_scale_range = crop_scale_range
        self.segment_size = segment_size      # -1: use the whole clip (up to maximum_num_frames), e.g. for validation
        self.image_size = image_size
        self.maximum_num_frames = maximum_num_frames
        self.occlusion_prob = float(occlusion_prob)
        self.occluders_root = occluders_root
        self.return_mica_image = return_mica_image
        if self.occlusion_prob > 0 and not occluders_root:
            raise ValueError('occlusion_prob > 0 requires dataset.occluders_root')

        self.video_fps = 25
        self.audio_sample_rate = 16000
        self.skipped_paths = set()

        self.transform = A.Compose([
                # color ones
                A.RandomBrightnessContrast(p=0.5),
                A.RandomGamma(p=0.5),
                A.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05, hue=0.05, p=0.25),
                A.CLAHE(p=0.255),
                A.RGBShift(p=0.25),
                A.Blur(p=0.1),
                # affine ones
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, border_mode=0, p=0.9),
            ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False), additional_targets={'mediapipe_keypoints': 'keypoints'})

    def __len__(self):
        return len(self.data_dictionary)

    def sample_frame_indices(self, num_frames, segment_size):
        if segment_size == -1:
            return np.arange(min(num_frames, self.maximum_num_frames))
        if num_frames > segment_size:
            start = np.random.randint(0, num_frames - segment_size)
            return np.arange(start, start + segment_size)
        # pad with the last frame
        return np.pad(np.arange(num_frames), (0, segment_size - num_frames), 'edge')

    def load_audio(self, wav_path, indices):
        start_sample = int(int(indices[0]) / self.video_fps * self.audio_sample_rate)
        if self.segment_size == -1:
            end_sample = int((int(indices[-1]) + 1) / self.video_fps * self.audio_sample_rate)
            num_samples = end_sample - start_sample
        else:
            num_samples = int(self.segment_size / self.video_fps * self.audio_sample_rate)

        audio_np, sr = sf.read(wav_path, start=start_sample, frames=num_samples, dtype="float32", always_2d=True)
        if sr != self.audio_sample_rate:
            raise InvalidMediaFormatError(
                f"Expected {self.audio_sample_rate} Hz audio, got {sr} Hz: {wav_path}"
            )

        waveform = torch.from_numpy(audio_np[:, 0])
        if waveform.size(0) < num_samples:
            waveform = torch.nn.functional.pad(waveform, (0, num_samples - waveform.size(0)), mode='constant', value=0.0)

        waveform = (waveform - waveform.mean()) / torch.sqrt(waveform.var() + 1e-7)
        return waveform

    def apply_augmentations(self, frames, fan_landmarks, mediapipe_landmarks, hull_masks):
        # albumentations needs flat keypoint lists
        num_frames = frames.shape[0]
        transformed = self.transform(images=frames, masks=1 - hull_masks,
                                     keypoints=fan_landmarks.reshape(-1, 2),
                                     mediapipe_keypoints=mediapipe_landmarks.reshape(-1, 2))
        return {
            'frames': transformed['images'],
            'landmarks_fan': transformed['keypoints'].reshape(num_frames, -1, 2),
            'landmarks_mediapipe': transformed['mediapipe_keypoints'].reshape(num_frames, -1, 2),
            'hull_masks': transformed['masks'],
        }

    def crop_frames_and_landmarks(self, frames, fan_landmarks, fan_landmarks_mask, mediapipe_landmarks, mediapipe_landmarks_mask):
        """Per-frame face crops from the landmark bounding boxes, smoothed over time (same as at test time)."""
        num_frames = len(frames)
        frame_h, frame_w = frames[0].shape[:2]
        frame_bboxes = np.full((num_frames, 4), np.nan, dtype=np.float32)
        for i in range(num_frames):
            if mediapipe_landmarks_mask[i]:
                lm = mediapipe_landmarks[i]
            elif fan_landmarks_mask[i]:
                lm = fan_landmarks[i]
            else:
                continue
            frame_bboxes[i] = [lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max()]

        valid = ~np.isnan(frame_bboxes).any(axis=1)
        if not np.any(valid):
            frame_bboxes[:] = np.array([0, 0, frame_w, frame_h], dtype=np.float32)
        else:
            valid_idx = np.where(valid)[0]
            for k in range(4):
                frame_bboxes[:, k] = np.interp(np.arange(num_frames), valid_idx, frame_bboxes[valid_idx, k])

        centers = np.stack([(frame_bboxes[:, 0] + frame_bboxes[:, 2]) * 0.5, (frame_bboxes[:, 1] + frame_bboxes[:, 3]) * 0.5], axis=1)
        sizes = np.maximum(((frame_bboxes[:, 2] - frame_bboxes[:, 0]) + (frame_bboxes[:, 3] - frame_bboxes[:, 1])) * 0.5, 10.0)
        smooth_alpha = 0.2
        for i in range(1, num_frames):
            centers[i] = smooth_alpha * centers[i] + (1.0 - smooth_alpha) * centers[i - 1]
            sizes[i] = smooth_alpha * sizes[i] + (1.0 - smooth_alpha) * sizes[i - 1]

        scale = self.crop_scale_range
        if isinstance(scale, (list, tuple)):
            scale = np.random.uniform(scale[0], scale[1])

        tforms, cropped_frames = [], []
        for i in range(num_frames):
            size = float(np.clip(sizes[i], 10.0, max(frame_h, frame_w) * 2.0))
            cx, cy = centers[i]
            tform, _ = estimate_crop_transform([cx - size * 0.5, cy - size * 0.5, cx + size * 0.5, cy + size * 0.5],
                                               scale=scale, image_size=self.image_size)
            tforms.append(tform)
            cropped_frames.append(cv2.warpAffine(frames[i], tform.params[0:2, :], (self.image_size, self.image_size), borderValue=0.0))
        cropped_frames = np.array(cropped_frames)
        landmarks_fan = np.array([apply_tform_to_landmarks(fan_landmarks[i], tforms[i].params) for i in range(num_frames)])
        landmarks_mediapipe = np.array([apply_tform_to_landmarks(mediapipe_landmarks[i], tforms[i].params) for i in range(num_frames)])

        # face hull masks (0 on the face)
        hull_masks = []
        for i in range(num_frames):
            if mediapipe_landmarks_mask[i] == 0 and fan_landmarks_mask[i] == 0:
                hull_masks.append(np.zeros((self.image_size, self.image_size), dtype=np.float32))
            elif mediapipe_landmarks_mask[i] == 1:
                hull_masks.append(create_mask(landmarks_mediapipe[i], (self.image_size, self.image_size), extend_to_forehead=False))
            else:
                hull_masks.append(create_mask(landmarks_fan[i], (self.image_size, self.image_size), extend_to_forehead=True))

        return {
            'frames': cropped_frames,
            'landmarks_fan': landmarks_fan,
            'landmarks_mediapipe': landmarks_mediapipe[:, mediapipe_indices, :2],   # landmarks with a FLAME correspondence
            'hull_masks': np.array(hull_masks),
        }

    def add_moving_occluder(self, frames, hull_masks):
        """Occlude a random sub-sequence (between K/2 and K frames) with a hand or object moving over the face."""
        random_length = np.random.randint(self.segment_size / 2, self.segment_size)
        start_idx = np.random.randint(0, len(frames) - random_length)
        end_idx = start_idx + random_length

        occl_cache = get_occl_cache(self.occluders_root)
        category = random.choice(list(occl_cache.keys()))
        occluder_img_raw, occluder_mask_raw = random.choice(occl_cache[category])
        scale = (1.2, 1.8) if category == 'hands' else (1.0, 1.5)
        occluder_augmentor = A.Compose([
            A.AdvancedBlur(p=0.3),
            A.OneOf([
                A.ImageCompression(quality_lower=70, quality_upper=90, p=0.5),
            ], p=0.5),
            A.Affine(scale=scale, rotate=(-15, 15), shear=(-8, 8), fit_output=True, p=0.7),
            A.RandomBrightnessContrast(p=0.5, brightness_limit=0.1, contrast_limit=0.1),
        ])
        occluder_img_aug, occluder_mask_aug = augment_occluder(
            occluder_augmentor, occluder_img_raw, occluder_mask_raw, cv2.boundingRect(hull_masks[0])
        )
        plan = generate_curved_occlusion_plan(occluder_img_aug, occluder_mask_aug, random_length=random_length, image_size=frames.shape[1])

        occl_frames = [frame.copy() for frame in frames]
        for i in range(start_idx, end_idx):
            if hull_masks[i].sum() > 0:
                occl_frames[i], _, _ = occlude_images(frames[i].copy(), hull_masks[i].copy(), plan, frame_idx=i)
        return np.stack(occl_frames)

    def __getitem__(self, index):
        sample = self.data_dictionary[index]
        try:
            vr = VideoReader(sample['source_path'], ctx=cpu(0))
            actual_fps = float(vr.get_avg_fps())
            if not np.isclose(actual_fps, self.video_fps, rtol=0.0, atol=0.01):
                raise InvalidMediaFormatError(
                    f"Expected {self.video_fps} fps video, got {actual_fps:.3f} fps: "
                    f"{sample['source_path']}"
                )
            indices = self.sample_frame_indices(len(vr), self.segment_size)
            frames = vr.get_batch(indices).asnumpy()

            fan_npz = np.load(sample['fan_landmarks_path'], mmap_mode='r')
            mediapipe_npz = np.load(sample['mediapipe_landmarks_path'], mmap_mode='r')

            fan_landmarks = fan_npz['landmarks'][indices]
            fan_landmarks_mask = fan_npz['mask'][indices].astype(bool)
            if 'scores' in fan_npz:
                fan_landmarks_mask[np.mean(fan_npz['scores'][indices], axis=1) < 0.5] = 0
            mediapipe_landmarks = mediapipe_npz['landmarks'][..., :2][indices]
            mediapipe_landmarks_mask = mediapipe_npz['mask'][indices]
            mica_images = batch_mica(fan_landmarks, frames) if self.return_mica_image else None

            cropped = self.crop_frames_and_landmarks(frames, fan_landmarks, fan_landmarks_mask, mediapipe_landmarks, mediapipe_landmarks_mask)

            if self.do_apply_augmentations:
                cropped = self.apply_augmentations(cropped['frames'], cropped['landmarks_fan'], cropped['landmarks_mediapipe'], cropped['hull_masks'])
            else:
                cropped['hull_masks'] = 1 - cropped['hull_masks']
            # from here on, hull_masks are 1 on the face

            clean_frames = torch.from_numpy(cropped['frames'].copy()).permute(0, 3, 1, 2).float() / 255.0
            if self.segment_size != -1 and random.random() < self.occlusion_prob:
                input_frames = self.add_moving_occluder(cropped['frames'], cropped['hull_masks'])
                input_frames = torch.from_numpy(input_frames).permute(0, 3, 1, 2).float() / 255.0
            else:
                input_frames = clean_frames

            result = {
                'img': input_frames,                # input to the encoder (possibly occluded)
                'noOccl_frames': clean_frames,      # clean frames, used as targets of the losses
                'landmarks_fan': torch.from_numpy(cropped['landmarks_fan']).float() / self.image_size * 2 - 1,
                'landmarks_mp': torch.from_numpy(cropped['landmarks_mediapipe']).float() / self.image_size * 2 - 1,
                'mask': torch.from_numpy(cropped['hull_masks']).float().unsqueeze(1),
                'flag_landmarks_fan': torch.from_numpy(fan_landmarks_mask).bool(),
                'flag_landmarks_mediapipe': torch.from_numpy(np.asarray(mediapipe_landmarks_mask)).bool(),
                'waveform': self.load_audio(sample['wav_path'], indices),
                'video_name': sample['source_path'].split('/')[-1],
            }
            if mica_images is not None:
                result['img_mica'] = mica_images
            return result
        except InvalidMediaFormatError as e:
            # Skip clips that are not 25 fps video / 16 kHz audio; warn once per file.
            if sample['source_path'] not in self.skipped_paths:
                self.skipped_paths.add(sample['source_path'])
                print(f'Skipping sample {index}: {e}')
            return None
        except Exception as e:
            print(e)
            print('Error fetching sample:', index, sample)
            return None
