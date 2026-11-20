import torch
import torch.nn as nn
import torch.nn.functional as F


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)



    
class DCE_LE_CE(nn.Module):
    """Production noise-aware LE-CE architecture used by the main experiments."""

    def __init__(self, learned_lambda=True, eps=1e-6):
        super().__init__()

        self.relu = nn.ReLU(inplace=True)
        self.learned_lambda = learned_lambda
        self.eps = eps
        number_f = 32
        # ---------------------------------------------------------
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)

        self.le_head = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        self.ce_head = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True) 
        self.ce_gate = nn.Conv2d(number_f * 2 + 4, 1, 1, 1, 0, bias=True)
    
    def apply_le(self, x, A_le, N, rho=0.5): #apply_le_noise_aware #0.5
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(A_le, 3, dim=1)
        noise_suppress = torch.clamp(1.0 - rho * N, 0.2, 1.0)
        for r in [r1, r2, r3, r4, r5, r6, r7, r8]:
            x = x + noise_suppress * r * (x ** 2 - x)
        return torch.clamp(x, 0.0, 1.0)

    def apply_ce(self, v, A_ce):
        c1, c2, c3, c4, c5, c6, c7, c8 = torch.split(A_ce, 3, dim=1) #1
        for c in [c1, c2, c3, c4, c5, c6, c7, c8]:
            v = v + c * (v ** 2) * (1.0 - v)
        return torch.clamp(v, 0.0, 1.0)

    def luminance(self, x):
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def normalize_map(self, m):
        m_min = m.amin(dim=(2, 3), keepdim=True)
        m_max = m.amax(dim=(2, 3), keepdim=True)
        return (m - m_min) / (m_max - m_min + self.eps)

    def color_noise_prior(self, x):
        mean_c = x.mean(dim=1, keepdim=True)
        color_map = x / (mean_c + self.eps)

        dx = F.pad(color_map[:, :, :, 1:] - color_map[:, :, :, :-1], (0, 1, 0, 0))
        dy = F.pad(color_map[:, :, 1:, :] - color_map[:, :, :-1, :], (0, 0, 0, 1))

        noise = torch.max(dx.abs(), dy.abs()).amax(dim=1, keepdim=True)
        noise = self.normalize_map(noise)
        return noise

    def local_contrast(self, x):
        y = self.luminance(x)
        mean = F.avg_pool2d(y, kernel_size=5, stride=1, padding=2)
        mean_sq = F.avg_pool2d(y * y, kernel_size=5, stride=1, padding=2)
        contrast = torch.sqrt(torch.clamp(mean_sq - mean * mean, min=0.0) + self.eps)

        return self.normalize_map(contrast)

    def value_only_fusion(self, le_img, ce_img, w_ce):
        v_le = le_img.amax(dim=1, keepdim=True)
        v_ce = ce_img.amax(dim=1, keepdim=True)
        v_out = v_le +  w_ce * (v_ce - v_le)
        scale = v_out / (v_le + self.eps)

        out = le_img * scale
        return torch.clamp(out, 0.0, 1.0)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))

        feat = torch.cat([x1, x6], dim=1)
        A_le =  torch.tanh(self.le_head(feat))  # [B, 24, H, W]

        A_ce =  torch.tanh(self.ce_head(feat))
        N = self.color_noise_prior(x)
        le_img = self.apply_le(x, A_le, N)
        ce_img = self.apply_ce(le_img, A_ce)
        B = self.luminance(le_img)
        C = self.local_contrast(le_img)
        H = torch.clamp(1.0 - B, 0.0, 1.0)
        gate_input = torch.cat([feat, B, C, N, H], dim=1)
        raw_gate = torch.sigmoid(self.ce_gate(gate_input))
        W_ce = torch.clamp(raw_gate * C * (1.0 - N) * H, 0.0, 1.0)
        fused_enhanced = self.value_only_fusion(le_img, ce_img, W_ce)
        C = self.local_contrast(le_img)
        Y = self.luminance(x)
        lambda1 = torch.sigmoid(30.0 * (Y - 0.50))

        enhanced = lambda1 * x + (1.0 - lambda1) * fused_enhanced
        enhanced = torch.clamp(enhanced, 0.0, 1.0)

        return enhanced, ce_img, le_img, A_le, A_ce, W_ce, N, C
    


