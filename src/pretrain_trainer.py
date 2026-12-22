import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from src.FLAME.FLAME import FLAME
from src.favor_encoder import PretrainEncoder
from src.models.MICA.mica import MICA
from src.renderer.renderer import Renderer
from src.renderer.util import batch_orth_proj


class PretrainTrainer(nn.Module):
    """Vision-only temporal pretraining used to produce pretrain.pt."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.smirk_encoder = PretrainEncoder(
            n_exp=config.arch.num_expression,
            n_shape=config.arch.num_shape,
        )
        self.flame = FLAME(
            n_exp=config.arch.num_expression,
            n_shape=config.arch.num_shape,
        )
        self.renderer = Renderer(render_full_head=False)
        self.mica = MICA()
        self.mica.eval()
        for parameter in self.mica.parameters():
            parameter.requires_grad_(False)
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.enable_amp)

    def configure_optimizers(self, n_steps):
        params = []
        if self.config.train.optimize_pose:
            params.extend(self.smirk_encoder.pose_encoder.parameters())
        if self.config.train.optimize_shape:
            params.extend(self.smirk_encoder.shape_encoder.parameters())
        if self.config.train.optimize_expression:
            params.extend(self.smirk_encoder.expression_encoder.parameters())
        if not params:
            raise ValueError('Pretraining requires at least one enabled encoder branch.')

        lr = 0.25 * self.config.train.lr
        if not hasattr(self, 'encoder_optimizer'):
            self.encoder_optimizer = torch.optim.Adam(params, lr=lr)
        else:
            for group in self.encoder_optimizer.param_groups:
                group['lr'] = lr
        self.encoder_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.encoder_optimizer,
            T_max=n_steps,
            eta_min=0.01 * lr,
        )
        n_params = sum(parameter.numel() for parameter in params if parameter.requires_grad)
        print('Number of trainable parameters', n_params)

    @staticmethod
    def _project_landmarks(flame_output, camera):
        projected = {}
        for name in ('landmarks_fan', 'landmarks_mp'):
            landmarks = batch_orth_proj(flame_output[name], camera)
            landmarks[:, :, 1:] = -landmarks[:, :, 1:]
            projected[name] = landmarks[..., :2]
        return projected

    def forward_and_losses(self, batch):
        cfg = self.config
        weights = cfg.train.loss_weights
        B, K = batch['img'].shape[:2]

        for key in ('img', 'landmarks_fan', 'landmarks_mp', 'img_mica'):
            batch[key] = batch[key].reshape(-1, *batch[key].shape[2:])
        batch['flag_landmarks_fan'] = batch['flag_landmarks_fan'].reshape(-1)
        batch['flag_landmarks_mediapipe'] = batch['flag_landmarks_mediapipe'].reshape(-1)

        encoder_output = self.smirk_encoder(batch['img'], B=B, K=K)
        flame_output = self.flame.forward(encoder_output)
        renderer_output = self.renderer.forward(
            flame_output['vertices'],
            encoder_output['cam'],
            landmarks_fan=flame_output['landmarks_fan'],
            landmarks_mp=flame_output['landmarks_mp'],
        )
        landmarks_pred = self._project_landmarks(flame_output, encoder_output['cam'])

        zero = encoder_output['expression_params'].new_zeros(())
        losses = {}

        flag_fan = batch['flag_landmarks_fan']
        losses['landmark_loss_fan'] = zero if not torch.any(flag_fan) else F.mse_loss(
            landmarks_pred['landmarks_fan'][flag_fan, :17],
            batch['landmarks_fan'][flag_fan, :17],
        )

        flag_mp = batch['flag_landmarks_mediapipe']
        losses['landmark_loss_mp'] = zero if not torch.any(flag_mp) else F.mse_loss(
            landmarks_pred['landmarks_mp'][flag_mp],
            batch['landmarks_mp'][flag_mp],
        )

        expression = encoder_output['expression_params'].reshape(B, K, -1)
        pose = encoder_output['pose_params'].reshape(B, K, -1)
        losses['expression_regularization'] = encoder_output['expression_params'].square().mean()
        losses['jaw_regularization'] = encoder_output['jaw_params'].square().mean()
        losses['shape_regularization'] = encoder_output['shape_params'].square().mean()
        losses['expression_smoothness'] = (expression[:, 1:] - expression[:, :-1]).square().mean()
        losses['pose_regularization'] = (pose[:, 1:] - pose[:, :-1]).square().mean()
        losses['mica_loss'] = self.mica.calculate_mica_shape_loss(
            encoder_output['shape_params'],
            batch['img_mica'],
            flag_fan,
        )

        loss = (
            (losses['landmark_loss_fan'] + losses['landmark_loss_mp']) * weights.landmark_loss
            + losses['expression_regularization'] * weights.expression_regularization
            + losses['jaw_regularization'] * weights.jaw_regularization
            + losses['expression_smoothness'] * weights.expression_smoothness
            + losses['shape_regularization'] * weights.shape_regularization
            + losses['pose_regularization'] * weights.pose_regularization
            + losses['mica_loss'] * weights.mica_loss
        )

        outputs = {
            'img': batch['img'].detach().cpu(),
            'rendered_img': renderer_output['rendered_img'].detach().cpu(),
        }
        scalar_losses = {
            key: value.item() if torch.is_tensor(value) else value
            for key, value in losses.items()
        }
        return outputs, scalar_losses, loss

    def step(self, batch, batch_idx, phase='train'):
        is_training = phase == 'train'
        self.train(is_training)
        self.mica.eval()
        torch.set_grad_enabled(is_training)

        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.config.enable_amp):
            outputs, losses, loss = self.forward_and_losses(batch)

        if is_training:
            self.encoder_optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            scale_before_step = self.scaler.get_scale()
            self.scaler.step(self.encoder_optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= scale_before_step:
                self.encoder_scheduler.step()

        if self.config.train.log_losses_every > 0 and batch_idx % self.config.train.log_losses_every == 0:
            values = ' '.join(f'{key}: {value:.6f}' for key, value in losses.items())
            print(f'[{phase}] {values}')
        return outputs

    def create_visualizations(self, outputs, save_path, num_frames=8):
        frames = list(range(min(num_frames, outputs['img'].shape[0])))
        rows = [outputs[key][frames] for key in ('img', 'rendered_img')]
        save_image(torch.cat(rows, dim=0), save_path, nrow=len(frames))

    def save_model(self, save_path):
        state_dict = {
            key: value
            for key, value in self.state_dict().items()
            if key.startswith('smirk_encoder.')
        }
        torch.save(state_dict, save_path)

    def load_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
            checkpoint = checkpoint['state_dict']
        current = self.state_dict()
        selected = {
            key: value
            for key, value in checkpoint.items()
            if key.startswith('smirk_encoder.')
            and key in current
            and current[key].shape == value.shape
        }
        self.load_state_dict(selected, strict=False)
        print(f'Loaded {len(selected)} pretraining encoder tensors from {checkpoint_path}')

