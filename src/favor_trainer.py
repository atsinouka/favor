import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

import src.utils.masking as masking_utils
from src.FLAME.FLAME import FLAME
from src.favor_encoder import FavorEncoder, load_pretrained_geometry
from src.losses.LipreadingLoss import LipreadingLoss
from src.losses.VGGPerceptualLoss import VGGPerceptualLoss
from src.losses.soft_dtw_cuda import SoftDTW
from src.renderer.renderer import Renderer
from src.renderer.util import batch_orth_proj
from src.smirk_generator import SmirkGenerator


def compute_infonce_loss(vision_feats, audio_feats, temperature=0.07):
    """Frame-level contrastive audio-visual sync loss. vision_feats, audio_feats: [B, T, C]"""
    B, T, C = vision_feats.shape
    v = F.normalize(vision_feats.reshape(B * T, C), dim=-1)
    a = F.normalize(audio_feats.reshape(B * T, C), dim=-1)

    logits = torch.matmul(v, a.T) / temperature
    labels = torch.arange(B * T, device=vision_feats.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2.0


class FavorTrainer(nn.Module):
    """Trains the audio-visual expression encoder of FAVOR.

    The pose/shape encoders and the SMIRK image generator are frozen. The generator turns the rendered FLAME mesh
    (+ masked input image) into an image, on which the lip-reading and (mouth-masked) perceptual losses are computed.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        weights = config.train.loss_weights

        self.smirk_encoder = FavorEncoder(n_exp=config.arch.num_expression, n_shape=config.arch.num_shape,
                                          modality_dropout_probs=config.arch.modality_dropout_probs)
        self.smirk_generator = SmirkGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5)
        for p in self.smirk_generator.parameters():
            p.requires_grad = False

        self.flame = FLAME(n_exp=config.arch.num_expression, n_shape=config.arch.num_shape)
        self.renderer = Renderer(render_full_head=False)
        self.face_probabilities = masking_utils.load_probabilities_per_FLAME_triangle()

        # ---------------- losses (frozen networks) ---------------- #
        self.lipreading_loss = LipreadingLoss(config)
        if weights.perceptual_vgg_loss > 0:
            self.vgg_loss = VGGPerceptualLoss()
        self.sdtw_landmarks = SoftDTW(use_cuda=True, gamma=0.1, normalize=True)
        self.sdtw_landmarks_cpu_fallback = SoftDTW(use_cuda=False, gamma=0.1, normalize=True)
        for module in [self.lipreading_loss, getattr(self, 'vgg_loss', None)]:
            if module is not None:
                module.eval()
                for p in module.parameters():
                    p.requires_grad_(False)

        self.scaler = torch.cuda.amp.GradScaler(enabled=config.enable_amp)

    # ------------------------------------------------------------------------------------------------ #
    def configure_optimizers(self, n_steps):
        """Called at the start of every epoch: the cosine learning-rate schedule restarts each epoch."""
        encoder_scale = .25
        lr = encoder_scale * self.config.train.lr
        if not hasattr(self, 'encoder_optimizer'):
            self.encoder_optimizer = torch.optim.Adam(self.smirk_encoder.expression_encoder.parameters(), lr=lr)
        else:
            for g in self.encoder_optimizer.param_groups:
                g['lr'] = lr
        print('Number of trainable parameters', sum(p.numel() for p in self.smirk_encoder.parameters() if p.requires_grad))
        self.encoder_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.encoder_optimizer, T_max=n_steps, eta_min=0.01 * lr)

    # ------------------------------------------------------------------------------------------------ #
    def forward_and_losses(self, batch, phase):
        cfg = self.config
        weights = cfg.train.loss_weights
        B, K = batch['img'].shape[:2]
        for key in ['img', 'noOccl_frames', 'landmarks_fan', 'landmarks_mp', 'mask']:
            batch[key] = batch[key].reshape(-1, *batch[key].shape[2:])   # [B*K, ...]
        batch['flag_landmarks_fan'] = batch['flag_landmarks_fan'].reshape(-1)
        batch['flag_landmarks_mediapipe'] = batch['flag_landmarks_mediapipe'].reshape(-1)
        img, clean_img = batch['img'], batch['noOccl_frames']

        # ---------------- 1. encode (possibly occluded) frames + audio into FLAME parameters ---------------- #
        # train: modality dropout, val: audio + video
        if phase == 'train':
            modality_mode = self.smirk_encoder.expression_encoder.sample_modality_mode(B, img.device)
        else:
            modality_mode = torch.zeros(B, device=img.device, dtype=torch.long)
        encoder_output = self.smirk_encoder(img, batch['waveform'], B=B, output_len=K, modality_mode=modality_mode)

        # ---------------- 2. FLAME, projection and rendering ---------------- #
        flame_output = self.flame.forward(encoder_output)
        renderer_output = self.renderer.forward(flame_output['vertices'], encoder_output['cam'],
                                                landmarks_fan=flame_output['landmarks_fan'], landmarks_mp=flame_output['landmarks_mp'])
        rendered_img = renderer_output['rendered_img']

        landmarks_pred = {}
        for name in ['landmarks_fan', 'landmarks_mp']:
            projected = batch_orth_proj(flame_output[name], encoder_output['cam'])
            projected[:, :, 1:] = -projected[:, :, 1:]
            landmarks_pred[name] = projected[..., :2]

        # ---------------- 3. SMIRK generator: rendered mesh + masked clean image -> image ---------------- #
        rendered_mask = 1 - (rendered_img == 0).all(dim=1, keepdim=True).float()
        npoints, _ = masking_utils.mesh_based_mask_uniform_faces(renderer_output['transformed_vertices'],
                                                                 flame_faces=self.flame.faces_tensor,
                                                                 face_probabilities=self.face_probabilities,
                                                                 mask_ratio=cfg.train.mask_ratio)
        extra_points = masking_utils.transfer_pixels(clean_img, npoints, npoints)
        masked_img = masking_utils.masking(clean_img, 1 - batch['mask'], extra_points, cfg.train.mask_dilation_radius,
                                           rendered_mask=rendered_mask)
        reconstructed_img = self.smirk_generator(torch.cat([rendered_img, masked_img], dim=1))

        losses = {}

        # ---------------- 4.1 lip-reading loss (cosine + Soft-DTW) ---------------- #
        lipread = self.lipreading_loss(clean_img, batch['landmarks_fan'], reconstructed_img, landmarks_pred['landmarks_fan'],
                                       flag_landmarks_fan=batch['flag_landmarks_fan'], K=K)
        losses['lipreading_loss_dtw'] = lipread['loss_dtw'] / cfg.train.dtw_div_lipreading
        losses['lipreading_loss'] = lipread['loss'] + losses['lipreading_loss_dtw']

        # ---------------- 4.2 landmark losses (MSE + Soft-DTW on mediapipe) ---------------- #
        flag_fan = batch['flag_landmarks_fan']
        losses['landmark_loss_fan'] = 0 if flag_fan.sum() == 0 else \
            F.mse_loss(landmarks_pred['landmarks_fan'][flag_fan, :17], batch['landmarks_fan'][flag_fan, :17])

        flag_mp = batch['flag_landmarks_mediapipe']
        if flag_mp.sum() == 0:
            losses['landmark_loss_mp'] = 0
        else:
            loss_mp = F.mse_loss(landmarks_pred['landmarks_mp'][flag_mp], batch['landmarks_mp'][flag_mp])
            valid_seqs = flag_mp.reshape(B, K).all(dim=1)
            if valid_seqs.sum() > 0:
                pred_valid = landmarks_pred['landmarks_mp'].reshape(B, K, -1)[valid_seqs].float()
                target_valid = batch['landmarks_mp'].reshape(B, K, -1)[valid_seqs].float()
                try:
                    loss_mp_dtw = self.sdtw_landmarks(pred_valid, target_valid).mean()
                except Exception as exc:
                    print('[FavorTrainer] Falling back to CPU landmark SoftDTW after CUDA failure: '
                          f'{type(exc).__name__}: {exc}')
                    self.sdtw_landmarks = self.sdtw_landmarks_cpu_fallback
                    loss_mp_dtw = self.sdtw_landmarks(pred_valid, target_valid).mean()
                losses['landmark_loss_mp_dtw'] = loss_mp_dtw / cfg.train.dtw_div_mediapipe
                loss_mp = loss_mp + losses['landmark_loss_mp_dtw']
            losses['landmark_loss_mp'] = loss_mp

        # ---------------- 4.3 regularization ---------------- #
        losses['expression_regularization'] = torch.mean(encoder_output['expression_params'] ** 2)
        losses['jaw_regularization'] = torch.mean(encoder_output['jaw_params'] ** 2)

        # ---------------- 4.4 perceptual loss outside the mouth region ---------------- #
        if weights.perceptual_vgg_loss > 0:
            mouth_exclusion_mask = self.lipreading_loss.build_mouth_exclusion_mask(clean_img, batch['landmarks_fan'][..., :2])
            keep_frame = (modality_mode != 2).repeat_interleave(K)
            if torch.any(keep_frame):
                losses['perceptual_vgg_loss'] = self.vgg_loss.forward_masked(
                    reconstructed_img[keep_frame],
                    clean_img[keep_frame],
                    mouth_exclusion_mask[keep_frame],
                )
            else:
                losses['perceptual_vgg_loss'] = reconstructed_img.new_zeros(())
        else:
            losses['perceptual_vgg_loss'] = 0

        # ---------------- 4.5 contrastive audio-visual sync loss (only sequences with both modalities) ---------------- #
        keep_idx = (modality_mode == 0).nonzero(as_tuple=False).squeeze(1)
        if len(keep_idx) > 0:
            losses['sync_loss'] = compute_infonce_loss(encoder_output['raw_vision_features'][keep_idx],
                                                       encoder_output['raw_audio_features'][keep_idx])
        else:
            losses['sync_loss'] = 0

        # ---------------- 5. total loss ---------------- #
        loss = losses['lipreading_loss'] * weights.lipreading_loss + \
               (losses['landmark_loss_fan'] + losses['landmark_loss_mp']) * weights.landmark_loss + \
               losses['expression_regularization'] * weights.expression_regularization + \
               losses['jaw_regularization'] * weights.jaw_regularization + \
               losses['perceptual_vgg_loss'] * weights.perceptual_vgg_loss + \
               losses['sync_loss'] * weights.sync_loss

        losses = {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}

        outputs = {
            'img': img,
            'noOccl_img': clean_img,
            'rendered_img': rendered_img,
            'masked_img': masked_img,
            'reconstructed_img': reconstructed_img,
            'mouths_gt': lipread['mouths_gt'],
            'mouths_pred': lipread['mouths_pred'],
        }
        outputs = {k: v.detach().cpu() for k, v in outputs.items()}
        outputs['modality_mode'] = modality_mode.cpu()
        return outputs, losses, loss

    def step(self, batch, batch_idx, phase='train'):
        self.train(phase == 'train')
        torch.set_grad_enabled(phase == 'train')

        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.config.enable_amp):
            outputs, losses, loss = self.forward_and_losses(batch, phase)

        if phase == 'train':
            self.encoder_optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            scale_before_step = self.scaler.get_scale()
            self.scaler.step(self.encoder_optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= scale_before_step:
                self.encoder_scheduler.step()

        if self.config.train.log_losses_every > 0 and batch_idx % self.config.train.log_losses_every == 0:
            loss_str = ' '.join(f'{k}: {v:.6f}' for k, v in losses.items())
            lr_str = f"encoder_lr: {self.encoder_optimizer.param_groups[0]['lr']:.8f}" if hasattr(self, 'encoder_optimizer') else ''
            print(f'[{phase}] {loss_str} {lr_str}')

        return outputs

    # ------------------------------------------------------------------------------------------------ #
    def create_visualizations(self, outputs, save_path, num_frames=8):
        """Rows: input (possibly occluded), clean frame, rendered mesh, generator input, generator output. Columns: frames."""
        frames = list(range(min(num_frames, outputs['img'].shape[0])))
        rows = [outputs[k][frames] for k in ['img', 'noOccl_img', 'rendered_img', 'masked_img', 'reconstructed_img']]
        save_image(torch.cat(rows, dim=0), save_path, nrow=len(frames))

    # ------------------------------------------------------------------------------------------------ #
    def save_model(self, save_path):
        """Saves the encoder (without the frozen wav2vec 2.0) and the generator."""
        state_dict = {k: v for k, v in self.state_dict().items()
                      if k.startswith(('smirk_encoder.', 'smirk_generator.')) and '.audio_encoder.' not in k}
        torch.save(state_dict, save_path)

    def load_pretrained_geometry(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        count = load_pretrained_geometry(self.smirk_encoder, checkpoint)
        print(f'Loaded {count} pose/shape tensors from {checkpoint_path}')

    def load_weights(self, checkpoint_path, prefix):
        """Load matching weights under `prefix`, such as the frozen SMIRK generator."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        current = self.state_dict()
        to_load, skipped = {}, []
        for k, v in checkpoint.items():
            if not k.startswith(prefix) or '.audio_encoder.' in k:
                continue
            if k in current:
                if current[k].shape != v.shape:
                    raise ValueError(f'Shape mismatch for {k} in {checkpoint_path}: {tuple(v.shape)} vs {tuple(current[k].shape)}')
                to_load[k] = v
            else:
                skipped.append(k)
        self.load_state_dict(to_load, strict=False)
        print(f'Loaded {len(to_load)} tensors with prefix "{prefix}" from {checkpoint_path}'
              + (f' (skipped {len(skipped)} tensors not in FAVOR, e.g. {skipped[0]})' if skipped else ''))
