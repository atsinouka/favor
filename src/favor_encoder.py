import torch
import torch.nn.functional as F
from torch import nn
import timm
import torchaudio


WAV2VEC2_PATH = 'assets/wav2vec2/wav2vec2_fairseq_base_ls960_asr_ls960.pth'

# modality modes: 0 = audio + video, 1 = audio dropped (video only), 2 = video dropped (audio only)
MODALITY_MODES = {'av': 0, 'video': 1, 'audio': 2}


def create_backbone(backbone_name, pretrained=False):
    backbone = timm.create_model(backbone_name,
                        pretrained=pretrained,
                        features_only=True)
    feature_dim = backbone.feature_info[-1]['num_chs']
    return backbone, feature_dim        # model, feature dim at the output


def create_wav2vec2(weights_path=WAV2VEC2_PATH):
    """wav2vec 2.0 base (960h ASR) from torchaudio, built offline from a local state dict.
    Pass weights_path=None to only build the architecture (e.g. when the weights come from a FAVOR checkpoint)."""
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = torchaudio.models.wav2vec2_model(**bundle._params)
    if weights_path is not None:
        state_dict = torch.load(weights_path, map_location='cpu')
        # same as torchaudio: drop the unused fairseq dictionary entries (1, 2, 3) of the CTC head
        for key in ['aux.weight', 'aux.bias']:
            t = state_dict[key]
            state_dict[key] = torch.stack([t[i] for i in range(t.size(0)) if i not in (1, 2, 3)])
        model.load_state_dict(state_dict)
    return model


class AudioVideoFusion(nn.Module):
    """Locality-constrained cross-attention: video features are the queries, audio features the keys/values."""
    def __init__(self, feature_dim=960, n_heads=4, bandwidth=5):
        super().__init__()
        self.bandwidth = bandwidth
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=n_heads,
            batch_first=True
        )
        self.locality_scale = nn.Parameter(torch.tensor(5.0))
        self.layer_norm = nn.LayerNorm(feature_dim)

    def forward(self, video_feats, audio_feats, modality_mode):
        B, T, C = video_feats.shape

        # Locality bias
        positions = torch.arange(T, device=video_feats.device)
        dist = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs().float()
        locality_scale = F.softplus(self.locality_scale)
        locality_bias = -locality_scale * (dist ** 2) / (self.bandwidth ** 2)
        locality_bias = locality_bias.masked_fill(dist > float(self.bandwidth), -1e4)
        locality_bias = locality_bias.unsqueeze(0).expand(B * self.cross_attn.num_heads, -1, -1)

        # Cross attention: video queries, audio keys/values
        aligned_audio, attn_weights = self.cross_attn(
            query=video_feats,
            key=audio_feats,
            value=audio_feats,
            attn_mask=locality_bias,
            need_weights=True
        )

        # Residual + Norm: this creates the filtering effect
        filtered_audio = self.layer_norm(audio_feats + aligned_audio)

        # If video is dropped, Q is all zeros and attention is meaningless: let audio pass through.
        video_dropped = (modality_mode == 2).view(B, 1, 1)
        filtered_audio = torch.where(video_dropped, audio_feats, filtered_audio)

        return filtered_audio, attn_weights


class PoseEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.encoder, feature_dim = create_backbone('tf_mobilenetv3_small_minimal_100')

        self.pose_cam_layers = nn.Sequential(
            nn.Conv1d(feature_dim, 256, kernel_size=7, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.shape_layers = nn.Linear(256, 6)       # Output 6 channels

        self.init_weights()

    def init_weights(self):
        self.shape_layers.weight.data *= 0.001
        self.shape_layers.bias.data *= 0.001

        self.shape_layers.weight.data[3] = 0
        self.shape_layers.bias.data[3] = 7 # pose scale

    def forward(self, img, B, K):
        features = self.encoder(img)[-1]
        features = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)

        features = features.reshape(B, K, features.shape[1])   # [B, T, C]
        features = features.permute(0, 2, 1)    # [B, C, T]
        pose_cam = self.pose_cam_layers(features)
        pose_cam = pose_cam.permute(0, 2, 1)    # [B, T, C]
        pose_cam = pose_cam.reshape(-1, pose_cam.shape[-1]) # [B*T, C]
        pose_cam = self.shape_layers(pose_cam)

        outputs = {}
        outputs['pose_params'] = pose_cam[...,:3]
        outputs['cam'] = pose_cam[...,3:]
        return outputs


class ShapeEncoder(nn.Module):
    def __init__(self, n_shape=300) -> None:
        super().__init__()

        self.encoder, feature_dim = create_backbone('tf_mobilenetv3_large_minimal_100')

        self.shape_layers = nn.Sequential(
            nn.Linear(feature_dim, n_shape)
        )

        self.init_weights()

    def init_weights(self):
        self.shape_layers[-1].weight.data *= 0
        self.shape_layers[-1].bias.data *= 0

    def forward(self, img):
        features = self.encoder(img)[-1]
        features = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)
        parameters = self.shape_layers(features).reshape(img.size(0), -1)
        return {'shape_params': parameters}


class VisionExpressionEncoder(nn.Module):
    """Temporal vision-only expression branch used to produce pretrain.pt."""
    def __init__(self, n_exp=50) -> None:
        super().__init__()
        self.n_exp = n_exp
        self.encoder, feature_dim = create_backbone('tf_mobilenetv3_large_minimal_100')
        self.expression_layers = nn.Sequential(
            nn.Conv1d(feature_dim, 256, kernel_size=7, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.linear_layer = nn.Linear(256, n_exp + 2 + 3)
        self.linear_layer.weight.data *= 0.1
        self.linear_layer.bias.data *= 0.1

    def forward(self, img, B, K):
        features = self.encoder(img)[-1]
        features = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        features = features.reshape(B, K, -1).permute(0, 2, 1)
        features = self.expression_layers(features).permute(0, 2, 1).reshape(B * K, -1)
        parameters = self.linear_layer(features)
        return {
            'expression_params': parameters[..., :self.n_exp],
            'eyelid_params': torch.clamp(parameters[..., self.n_exp:self.n_exp + 2], 0, 1),
            'jaw_params': torch.cat([
                F.relu(parameters[..., self.n_exp + 2].unsqueeze(-1)),
                torch.clamp(parameters[..., self.n_exp + 3:self.n_exp + 5], -.2, .2),
            ], dim=-1),
        }


class PretrainEncoder(nn.Module):
    """Vision-only temporal encoder used for pose, shape and expression pretraining."""
    def __init__(self, n_exp=50, n_shape=300) -> None:
        super().__init__()
        self.pose_encoder = PoseEncoder()
        self.shape_encoder = ShapeEncoder(n_shape=n_shape)
        self.expression_encoder = VisionExpressionEncoder(n_exp=n_exp)

    def forward(self, img, B, K):
        outputs = {}
        outputs.update(self.pose_encoder(img, B, K))
        outputs.update(self.shape_encoder(img))
        outputs.update(self.expression_encoder(img, B, K))
        return outputs


class AudioHead(nn.Module):
    def __init__(self):
        super().__init__()
        num_feats = 768

        # Downsampling 50fps -> 25fps and learn temporal info for sync image-audio
        self.conv0 = nn.Conv1d(num_feats, num_feats, kernel_size=5, stride=2, padding=2)

        self.conv1 = nn.Conv1d(num_feats, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(128)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv0(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        x = x.permute(0, 2, 1)
        return x


class AudioVisionExpressionEncoder(nn.Module):
    def __init__(self, n_exp=50, modality_dropout_probs=None, wav2vec2_path=WAV2VEC2_PATH) -> None:
        super().__init__()
        self.n_exp = n_exp

        # Modality dropout: e.g. 0.25 -> 25% video only, 25% audio only, 50% both
        probs = modality_dropout_probs or {'audio': 0.25, 'video': 0.25}
        self.modality_dropout_probs = {
            'audio': float(probs.get('audio', 0.25)),
            'video': float(probs.get('video', 0.25)),
        }

        # Audio (frozen wav2vec 2.0)
        self.audio_encoder = create_wav2vec2(wav2vec2_path)
        for param in self.audio_encoder.parameters():
            param.requires_grad = False

        self.head = AudioHead()
        self.projection = nn.Linear(128, 960)

        # Vision
        self.vision_encoder, self.vision_feature_dim = create_backbone('tf_mobilenetv3_large_minimal_100')

        self.vision_norm = nn.LayerNorm(self.vision_feature_dim)
        self.audio_norm = nn.LayerNorm(self.vision_feature_dim)

        self.fusion = AudioVideoFusion(feature_dim=960, bandwidth=5)

        self.temp_layers = nn.Sequential(
            nn.Conv1d(1920, 960, kernel_size=7, padding=3),     # concat vision - audio
            nn.BatchNorm1d(960),
            nn.ReLU(inplace=True),
            nn.Conv1d(960, 960, kernel_size=5, padding=2),
            nn.BatchNorm1d(960),
            nn.ReLU(inplace=True)
        )

        self.fc = nn.Linear(960, n_exp+2+3)

        self.init_weights()

    def init_weights(self):
        self.projection.weight.data *= 0.001
        self.projection.bias.data *= 0.001
        self.fc.weight.data *= 0.001
        self.fc.bias.data *= 0.001

    def sample_modality_mode(self, batch_size, device):
        p_drop_audio = self.modality_dropout_probs['audio']
        p_drop_video = self.modality_dropout_probs['video']
        rand_tensor = torch.rand(batch_size, device=device)
        mode = torch.zeros(batch_size, device=device, dtype=torch.long)
        mode = torch.where(rand_tensor <= p_drop_audio, torch.ones_like(mode), mode)
        mode = torch.where((rand_tensor > p_drop_audio) & (rand_tensor <= (p_drop_audio + p_drop_video)),
                           torch.full_like(mode, 2), mode)
        return mode

    def apply_modality_mask(self, vision_feats, audio_feats, mode):
        """mode: tensor [B] with values {0: both, 1: drop audio, 2: drop video}"""
        B = vision_feats.shape[0]
        if mode.ndim != 1 or mode.shape[0] != B:
            raise ValueError(f"Expected modality mode shape [{B}], got {tuple(mode.shape)}")
        mode = mode.to(device=vision_feats.device, dtype=torch.long)
        audio_mask = (mode != 1).float().view(B, 1, 1)
        video_mask = (mode != 2).float().view(B, 1, 1)
        n_active = audio_mask + video_mask
        scale = 2.0 / n_active.clamp(min=1.0)
        return vision_feats * video_mask * scale, audio_feats * audio_mask * scale

    def forward(self, img, audio, output_len, modality_mode):
        vision_features = self.vision_encoder(img)[-1]
        vision_features = F.adaptive_avg_pool2d(vision_features, (1, 1)).squeeze(-1).squeeze(-1)

        audio_features, _ = self.audio_encoder.extract_features(audio)
        audio_features = audio_features[-1]
        audio_features = self.head(audio_features)
        audio_features = self.projection(audio_features)
        audio_features = F.relu(audio_features)

        B = vision_features.shape[0] // output_len
        vision_features = vision_features.reshape(B, output_len, -1)
        audio_features = audio_features.reshape(B, output_len, -1)

        vision_features = self.vision_norm(vision_features)
        audio_features = self.audio_norm(audio_features)

        # Raw normalized features for the contrastive sync loss (before modality dropout)
        raw_vision_features = vision_features.clone()
        raw_audio_features = audio_features.clone()

        vision_features, audio_features = self.apply_modality_mask(vision_features, audio_features, modality_mode)

        # Align and filter audio
        audio_for_fuse, alignment = self.fusion(vision_features, audio_features, modality_mode)

        # Fuse
        features = torch.cat([vision_features, audio_for_fuse], dim=-1)
        features = features.permute(0, 2, 1)  # [B, C, T]
        features = self.temp_layers(features)
        features = features.permute(0, 2, 1)  # [B, T, C]
        features = features.reshape(-1, features.shape[-1])

        parameters = self.fc(features)
        outputs = {
            'expression_params': parameters[..., :self.n_exp],
            'eyelid_params': torch.clamp(parameters[..., self.n_exp:self.n_exp + 2], 0, 1),
            'jaw_params': torch.cat([
                F.relu(parameters[..., self.n_exp + 2].unsqueeze(-1)),
                torch.clamp(parameters[..., self.n_exp + 3:self.n_exp + 5], -.2, .2)
            ], dim=-1),
            'raw_vision_features': raw_vision_features,
            'raw_audio_features': raw_audio_features,
            'alignment': alignment,
            'modality_mode': modality_mode,
        }
        return outputs


class FavorEncoder(nn.Module):
    def __init__(self, n_exp=50, n_shape=300, modality_dropout_probs=None, wav2vec2_path=WAV2VEC2_PATH) -> None:
        super().__init__()

        self.pose_encoder = PoseEncoder()

        self.shape_encoder = ShapeEncoder(n_shape=n_shape)

        self.expression_encoder = AudioVisionExpressionEncoder(
            n_exp=n_exp,
            modality_dropout_probs=modality_dropout_probs,
            wav2vec2_path=wav2vec2_path,
        )

    def forward(self, img, waveform, B, output_len=25, modality_mode=None):
        """
        img: [B*output_len, 3, 224, 224] cropped face frames at 25 fps
        waveform: [B, num_samples] 16 kHz audio aligned with the frames (num_samples = output_len / 25 * 16000)
        modality_mode: tensor [B] with values {0: audio+video, 1: video only, 2: audio only}. Defaults to audio+video.
        """
        if modality_mode is None:
            modality_mode = torch.zeros(B, dtype=torch.long, device=img.device)

        # pose and shape encoders are kept frozen (pretrained SMIRK-style encoders)
        self.pose_encoder.eval()
        self.shape_encoder.eval()

        outputs = {}
        outputs.update(self.pose_encoder(img, B, output_len))
        outputs.update(self.shape_encoder(img))
        outputs.update(self.expression_encoder(
            img=img,
            audio=waveform,
            output_len=output_len,
            modality_mode=modality_mode,
        ))
        return outputs


def load_favor_encoder(encoder, checkpoint):
    """Load the 'smirk_encoder.*' weights of a FAVOR checkpoint into a FavorEncoder.
    Checkpoints may omit frozen wav2vec 2.0 weights, which are loaded from
    WAV2VEC2_PATH when the encoder is built."""
    if 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        checkpoint = checkpoint['state_dict']
    ignored_legacy_heads = (
        'smirk_encoder.expression_encoder.fc_audio.',
        'smirk_encoder.expression_encoder.fc_vision.',
    )
    state_dict = {
        k.replace('smirk_encoder.', '', 1): v
        for k, v in checkpoint.items()
        if k.startswith('smirk_encoder.') and not k.startswith(ignored_legacy_heads)
    }
    # Newer PyTorch weight_norm checkpoints use parametrization names, while
    # PyTorch 2.0's torchaudio model expects the same tensors as weight_g/v.
    current_keys = encoder.state_dict().keys()
    for key in list(state_dict):
        for source, target in (
            ('parametrizations.weight.original0', 'weight_g'),
            ('parametrizations.weight.original1', 'weight_v'),
        ):
            if key.endswith(source):
                compatible_key = key[:-len(source)] + target
                if key not in current_keys and compatible_key in current_keys:
                    if compatible_key in state_dict:
                        raise RuntimeError(f'Duplicate checkpoint weight: {compatible_key}')
                    state_dict[compatible_key] = state_dict.pop(key)
                break
    missing, unexpected = encoder.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.startswith('expression_encoder.audio_encoder.')]
    if missing or unexpected:
        raise RuntimeError(f'Error loading FAVOR checkpoint. Missing keys: {missing}. Unexpected keys: {unexpected}')

def load_pretrained_geometry(encoder, checkpoint):
    """Load only pose and shape from a vision-only pretraining checkpoint."""
    if 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        checkpoint = checkpoint['state_dict']

    current = encoder.state_dict()
    prefixes = ('pose_encoder.', 'shape_encoder.')
    selected = {}
    incompatible = []
    for source_key, value in checkpoint.items():
        key = source_key
        if key.startswith('smirk_encoder.'):
            key = key[len('smirk_encoder.'):]
        if not key.startswith(prefixes):
            continue
        if key in current and current[key].shape == value.shape:
            selected[key] = value
        else:
            incompatible.append(source_key)

    required = {key for key in current if key.startswith(prefixes)}
    missing = sorted(required - set(selected))
    if missing or incompatible:
        raise RuntimeError(
            'Geometry checkpoint does not match the FAVOR pose/shape encoders. '
            f'Missing: {missing}; incompatible: {incompatible}'
        )

    encoder.load_state_dict(selected, strict=False)
    for branch in (encoder.pose_encoder, encoder.shape_encoder):
        branch.eval()
        for parameter in branch.parameters():
            parameter.requires_grad_(False)
    return len(selected)
