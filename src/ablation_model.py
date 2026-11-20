"""LE-CE variants used only by the architecture and noise ablations.

The production architecture remains in model.py.  Keeping the switches here
prevents experimental controls from silently changing the model used by the
main PPE, exposure, export, and downstream pipelines.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import weights_init


class AblationDCE_LE_CE(nn.Module):
    VARIANTS = (
        "le_only",
        "le_ce_no_gate",
        "le_ce_gated",
        "le_ce_gated_noise_le",
        "le_ce_gated_noise_ce",
        "le_ce_gated_noise_loss",
        "full",
    )

    def __init__(self, learned_lambda=True, eps=1e-6, variant="full"):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(
                f"Unknown LE-CE ablation variant {variant!r}; "
                f"choose from {self.VARIANTS}"
            )
        self.relu = nn.ReLU(inplace=True)
        self.learned_lambda = learned_lambda
        self.eps = eps
        self.variant = variant
        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.le_head = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        self.ce_head = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        self.ce_gate = nn.Conv2d(number_f * 2 + 4, 1, 1, 1, 0, bias=True)

    def apply_le(self, x, curves, noise, rho=0.5):
        noise_suppress = torch.clamp(1.0 - rho * noise, 0.2, 1.0)
        for curve in torch.split(curves, 3, dim=1):
            x = x + noise_suppress * curve * (x ** 2 - x)
        return torch.clamp(x, 0.0, 1.0)

    @staticmethod
    def apply_ce(value, curves):
        for curve in torch.split(curves, 3, dim=1):
            value = value + curve * (value ** 2) * (1.0 - value)
        return torch.clamp(value, 0.0, 1.0)

    @staticmethod
    def luminance(x):
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def normalize_map(self, value):
        minimum = value.amin(dim=(2, 3), keepdim=True)
        maximum = value.amax(dim=(2, 3), keepdim=True)
        return (value - minimum) / (maximum - minimum + self.eps)

    def color_noise_prior(self, x):
        channel_mean = x.mean(dim=1, keepdim=True)
        colour = x / (channel_mean + self.eps)
        dx = F.pad(colour[:, :, :, 1:] - colour[:, :, :, :-1], (0, 1, 0, 0))
        dy = F.pad(colour[:, :, 1:, :] - colour[:, :, :-1, :], (0, 0, 0, 1))
        noise = torch.max(dx.abs(), dy.abs()).amax(dim=1, keepdim=True)
        return self.normalize_map(noise)

    def local_contrast(self, x):
        luminance = self.luminance(x)
        mean = F.avg_pool2d(luminance, kernel_size=5, stride=1, padding=2)
        mean_sq = F.avg_pool2d(luminance * luminance, kernel_size=5,
                               stride=1, padding=2)
        contrast = torch.sqrt(
            torch.clamp(mean_sq - mean * mean, min=0.0) + self.eps
        )
        return self.normalize_map(contrast)

    def value_only_fusion(self, le_image, ce_image, ce_weight):
        le_value = le_image.amax(dim=1, keepdim=True)
        ce_value = ce_image.amax(dim=1, keepdim=True)
        output_value = le_value + ce_weight * (ce_value - le_value)
        return torch.clamp(le_image * output_value / (le_value + self.eps), 0.0, 1.0)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        features = torch.cat([x1, x6], dim=1)
        le_curves = torch.tanh(self.le_head(features))
        ce_curves = torch.tanh(self.ce_head(features))
        noise = self.color_noise_prior(x)

        noise_aware_le = self.variant in {"le_ce_gated_noise_le", "full"}
        noise_aware_ce = self.variant in {"le_ce_gated_noise_ce", "full"}
        le_noise = noise if noise_aware_le else torch.zeros_like(noise)
        ce_noise = noise if noise_aware_ce else torch.zeros_like(noise)
        le_image = self.apply_le(x, le_curves, le_noise)

        if self.variant == "le_only":
            ce_curves = torch.zeros_like(ce_curves)
            ce_image = le_image
            ce_weight = torch.zeros_like(noise)
            fused = le_image
        else:
            ce_image = self.apply_ce(le_image, ce_curves)
            brightness = self.luminance(le_image)
            contrast = self.local_contrast(le_image)
            darkness = torch.clamp(1.0 - brightness, 0.0, 1.0)
            if self.variant == "le_ce_no_gate":
                ce_weight = torch.ones_like(noise)
            else:
                gate_input = torch.cat(
                    [features, brightness, contrast, ce_noise, darkness], dim=1
                )
                ce_weight = torch.sigmoid(self.ce_gate(gate_input)) * contrast * darkness
                if noise_aware_ce:
                    ce_weight = ce_weight * (1.0 - noise)
                ce_weight = torch.clamp(ce_weight, 0.0, 1.0)
            fused = self.value_only_fusion(le_image, ce_image, ce_weight)

        contrast = self.local_contrast(le_image)
        raw_luminance = self.luminance(x)
        raw_blend = torch.sigmoid(30.0 * (raw_luminance - 0.50))
        enhanced = torch.clamp(raw_blend * x + (1.0 - raw_blend) * fused, 0.0, 1.0)
        return (enhanced, ce_image, le_image, le_curves, ce_curves,
                ce_weight, noise, contrast)


__all__ = ["AblationDCE_LE_CE", "weights_init"]
