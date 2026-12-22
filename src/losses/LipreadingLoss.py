import torch
import torch.nn as nn
import torchvision.transforms.functional as F_v
from configparser import ConfigParser

from src.lipreading.model import Lipreading
from src.lipreading.transform import Compose, Normalize, CenterCrop, Identity
from src.losses.soft_dtw_cuda import SoftDTW


class LipreadingLoss(nn.Module):
    """Lip-reading perceptual loss (frozen LRS3 visual speech recognition model).

    Mouths are cropped from the ground-truth and the reconstructed images and encoded with the lip reader.
    Returns
      - 'loss':     frame-wise cosine distance of the features (hinged at 0.6)
      - 'loss_dtw': Soft-DTW between the feature sequences (robust to small audio-visual offsets)
    """
    def __init__(self, config, gamma=0.1):
        super().__init__()

        self.config = config
        self._crop_width = 96
        self._crop_height = 96
        self._window_margin = 12
        self._start_idx = 48
        self._stop_idx = 68
        crop_size = (88, 88)
        (mean, std) = (0.421, 0.165)

        # ---- transform mouths before going into the lipread network for loss ---- #
        self.mouth_transform = Compose([
            Normalize(0.0, 1.0),
            CenterCrop(crop_size),
            Normalize(mean, std),
            Identity()]
        )
        lipread_config = ConfigParser()
        lipread_config.read('src/losses/lipread_config.ini')
        self.lip_reader = Lipreading(lipread_config, device=self.config.device)

        self.sdtw = SoftDTW(use_cuda=True, gamma=gamma, normalize=True)
        self.sdtw_cpu_fallback = SoftDTW(use_cuda=False, gamma=gamma, normalize=True)

    def forward(self, original_images, original_lmk, predicted_images, predicted_lmk, flag_landmarks_fan, K=1):
        mouths_gt_pre = self.cut_mouth(original_images, original_lmk[..., :2])
        mouths_pred_pre = self.cut_mouth(predicted_images, predicted_lmk[..., :2])

        mouths_gt = self.mouth_transform(mouths_gt_pre)
        mouths_pred = self.mouth_transform(mouths_pred_pre)

        B = mouths_gt.shape[0] // K
        mouths_gt = mouths_gt.view(B, K, mouths_gt.shape[-2], mouths_gt.shape[-1])
        mouths_pred = mouths_pred.view(B, K, mouths_pred.shape[-2], mouths_pred.shape[-1])

        self.lip_reader.eval()
        self.lip_reader.model.eval()

        lip_features_gt = self.lip_reader.model.encoder(mouths_gt, None, extract_resnet_feats=True)      # [B, K, D]
        lip_features_pred = self.lip_reader.model.encoder(mouths_pred, None, extract_resnet_feats=True)  # [B, K, D]

        # only sequences where FAN landmarks are valid in every frame contribute
        valid_seqs = flag_landmarks_fan.view(B, K).all(dim=1)

        # ---- frame-wise cosine distance ---- #
        cosine_similarity = (lip_features_gt * lip_features_pred).sum(2) / torch.linalg.norm(lip_features_pred, dim=2) / torch.linalg.norm(lip_features_gt, dim=2)
        loss = torch.relu(1 - cosine_similarity - 0.6)
        loss = (loss * valid_seqs.unsqueeze(1)).mean()

        # ---- Soft-DTW between feature sequences ---- #
        if valid_seqs.sum() == 0:
            loss_dtw = torch.tensor(0.0, device=lip_features_gt.device)
        else:
            pred_valid = lip_features_pred[valid_seqs].float()
            gt_valid = lip_features_gt[valid_seqs].float()
            try:
                with torch.autocast(device_type=pred_valid.device.type, enabled=False):
                    loss_dtw = self.sdtw(pred_valid, gt_valid).mean()
            except Exception as exc:
                print(f"[LipreadingLoss] Falling back to CPU SoftDTW after CUDA failure: {type(exc).__name__}: {exc}")
                self.sdtw = self.sdtw_cpu_fallback
                loss_dtw = self.sdtw(pred_valid, gt_valid).mean()

        return {
            'loss': loss,
            'loss_dtw': loss_dtw,
            'mouths_gt': mouths_gt_pre,
            'mouths_pred': mouths_pred_pre
        }

    def _mouth_centers(self, landmarks, image_shape):
        """Temporally smoothed mouth-crop centers (in pixels), clamped so that the crop stays inside the image."""
        H, W = image_shape
        half_h = self._crop_height // 2
        half_w = self._crop_width // 2

        landmarks = landmarks * 112 + 112
        centers = []
        for frame_idx in range(len(landmarks)):
            window_margin = min(self._window_margin // 2, frame_idx, len(landmarks) - 1 - frame_idx)
            smoothed_landmarks = landmarks[frame_idx - window_margin:frame_idx + window_margin + 1].mean(dim=0)
            smoothed_landmarks += landmarks[frame_idx].mean(dim=0) - smoothed_landmarks.mean(dim=0)

            center_x, center_y = torch.mean(smoothed_landmarks[self._start_idx:self._stop_idx], dim=0)
            center_x = center_x.round()
            center_y = center_y.round()

            if center_y - half_h < 0:
                center_y = half_h
            if center_x - half_w < 0:
                center_x = half_w
            if center_y + half_h > H:
                center_y = H - half_h
            if center_x + half_w > W:
                center_x = W - half_w
            centers.append((int(center_y), int(center_x)))
        return centers

    def cut_mouth(self, images, landmarks):
        """ function adapted from https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages"""
        half_h = self._crop_height // 2
        half_w = self._crop_width // 2
        mouth_sequence = []
        for frame, (cy, cx) in zip(images, self._mouth_centers(landmarks, images.shape[-2:])):
            img = F_v.rgb_to_grayscale(frame).squeeze()
            mouth_sequence.append(img[..., cy - half_h: cy + half_h, cx - half_w: cx + half_w])
        return torch.stack(mouth_sequence, dim=0)

    def build_mouth_exclusion_mask(self, images, landmarks):
        """Binary mask [N, 1, H, W]: 0 inside the mouth crop used by the lip reader, 1 elsewhere."""
        half_h = self._crop_height // 2
        half_w = self._crop_width // 2
        mask = torch.ones((images.shape[0], 1, images.shape[-2], images.shape[-1]), device=images.device, dtype=images.dtype)
        for frame_idx, (cy, cx) in enumerate(self._mouth_centers(landmarks[..., :2], images.shape[-2:])):
            mask[frame_idx, 0, cy - half_h: cy + half_h, cx - half_w: cx + half_w] = 0.0
        return mask
