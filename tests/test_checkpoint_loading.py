"""Checkpoint interoperability checks without model downloads."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm

from src.favor_encoder import load_favor_encoder


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # wav2vec 2.0's positional convolution normalizes over the kernel axis.
        self.conv = weight_norm(nn.Conv1d(4, 4, 3, padding=1, groups=2), dim=2)

    def forward(self, inputs):
        return self.conv(inputs)


def checkpoint(encoder):
    return {'smirk_encoder.' + key: value for key, value in encoder.state_dict().items()}


class CheckpointLoadingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.inputs = torch.randn(2, 4, 8)

    def test_parametrized_checkpoint_preserves_predictions(self):
        magnitude = torch.rand(1, 1, 3) + 0.5
        direction = torch.randn(4, 2, 3)
        bias = torch.randn(4)
        state = {
            'smirk_encoder.conv.parametrizations.weight.original0': magnitude,
            'smirk_encoder.conv.parametrizations.weight.original1': direction,
            'smirk_encoder.conv.bias': bias,
        }
        target = Encoder()
        load_favor_encoder(target, {'state_dict': state})
        normalized_weight = direction * magnitude / direction.norm(dim=(0, 1), keepdim=True)
        expected = F.conv1d(self.inputs, normalized_weight, bias, padding=1, groups=2)
        torch.testing.assert_close(target(self.inputs), expected)

    def test_legacy_checkpoint_preserves_predictions(self):
        source = Encoder()
        target = Encoder()
        load_favor_encoder(target, checkpoint(source))
        torch.testing.assert_close(target(self.inputs), source(self.inputs))

    def test_missing_required_weight_is_rejected(self):
        state = checkpoint(Encoder())
        del state['smirk_encoder.conv.bias']
        with self.assertRaisesRegex(RuntimeError, 'Missing keys'):
            load_favor_encoder(Encoder(), state)

    def test_unexpected_weight_is_rejected(self):
        state = checkpoint(Encoder())
        state['smirk_encoder.unexpected'] = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, 'Unexpected keys'):
            load_favor_encoder(Encoder(), state)


if __name__ == '__main__':
    unittest.main()
