import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

try:
    from .backbone import ResNet18, ResNet34
except ImportError:
    from models.backbone import ResNet18, ResNet34


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


def conv_3x3(in_channel, out_channel, dropout=0.0):
    return nn.Sequential(
        nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(inplace=True),
        nn.Dropout2d(dropout),
    )


def conv_1x1(in_channel, out_channel, dropout=0.0):
    return nn.Sequential(
        nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(inplace=True),
        nn.Dropout2d(dropout),
    )


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True, dropout=0.0):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            self.default_act if act is True
            else act if isinstance(act, nn.Module)
            else nn.Identity()
        )
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        return self.drop(self.act(self.bn(self.conv(x))))


class FractionalGaborFilter(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, order, angles, scales):
        super().__init__()
        self.real_weights = nn.ParameterList()
        for angle in angles:
            for scale in scales:
                real_weight = self.generate_fractional_gabor(
                    in_channels, out_channels, kernel_size, order, angle, scale
                )
                self.real_weights.append(nn.Parameter(real_weight))

    def generate_fractional_gabor(self, in_channels, out_channels, size, order, angle, scale):
        x, y = np.meshgrid(np.linspace(-1, 1, size[0]), np.linspace(-1, 1, size[1]))
        x_theta = x * np.cos(angle) + y * np.sin(angle)
        y_theta = -x * np.sin(angle) + y * np.cos(angle)
        real_part = (
            np.exp(-((x_theta ** 2 + (y_theta / scale) ** 2) ** order))
            * np.cos(2 * np.pi * x_theta / scale)
        )
        real_weight = torch.tensor(real_part, dtype=torch.float32).view(1, 1, size[0], size[1])
        real_weight = real_weight.repeat(out_channels, 1, 1, 1)
        return real_weight

    def forward(self, x):
        real_weights = [weight for weight in self.real_weights]
        real_result = sum(weight * x for weight in real_weights)
        return real_result


class GaborSingle(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, order, angles, scales):
        super().__init__()
        self.gabor = FractionalGaborFilter(
            in_channels, out_channels, kernel_size, order, angles, scales
        )
        self.t = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]),
            requires_grad=True,
        )
        nn.init.normal_(self.t)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.gabor(self.t)
        out = F.conv2d(x, out, stride=1, padding=(out.shape[-2] - 1) // 2)
        out = self.relu(out)
        out = F.dropout(out, 0.3, training=self.training)
        out = F.pad(out, (1, 0, 1, 0), mode="constant", value=0)
        out = F.max_pool2d(out, 2, stride=1, padding=0)
        return out


class GaborFPU(nn.Module):
    def __init__(self, in_channels, out_channels, order=0.25,
                 angles=[0, 45, 90, 135], scales=[1, 2, 3, 4], dropout=0.0):
        super().__init__()
        self.gabor = GaborSingle(
            in_channels // 4, out_channels // 4, (3, 3), order, angles, scales
        )
        self.fc = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        channels_per_group = x.shape[1] // 4
        x1, x2, x3, x4 = torch.split(x, channels_per_group, 1)
        x_out = torch.cat(
            [self.gabor(x1), self.gabor(x2), self.gabor(x3), self.gabor(x4)], dim=1
        )
        x_out = self.fc(x_out)
        x_out = self.drop(x_out)
        if x.shape[1] == x_out.shape[1]:
            x_out = x_out + x
        return x_out


class SPU(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.c1 = Conv(in_channels // 2, in_channels // 2, 3, g=in_channels // 2, dropout=dropout)
        self.c2 = Conv(in_channels // 2, in_channels // 2, 5, g=in_channels // 2, dropout=dropout)
        self.c3 = Conv(in_channels, out_channels, 1, dropout=dropout)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        x1, x2 = torch.split(x, x.shape[1] // 2, dim=1)
        x1 = self.c1(x1)
        x2 = self.c2(x2 + x1)
        x_out = torch.cat([x1, x2], dim=1)
        x_out = self.c3(x_out)
        x_out = self.drop(x_out)
        if x.shape[1] == x_out.shape[1]:
            x_out = x_out + x
        return x_out


class SFT_Conv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        order=0.25,
        filter="FrGT",
        select_method: str = "cva",
        smooth_kernel: int = 3,
        temporal_mode: str = None,
        temporal_kernel_size: int = 9,
        temporal_dropout: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.select_method = select_method.lower()
        self.smooth_kernel = max(1, int(smooth_kernel))
        self.eps = 1e-6
        self.PWC0 = Conv(in_channels, in_channels // 2, 1, dropout=dropout)
        self.PWC1 = Conv(in_channels, in_channels // 2, 1, dropout=dropout)
        self.SPU = SPU(in_channels // 2, out_channels // 2, dropout=dropout)
        self.FPU = GaborFPU(in_channels // 2, out_channels // 2, order, dropout=dropout)
        self.PWC_o = Conv(out_channels, out_channels, 1, dropout=dropout)
        self.temporal_mode = None if temporal_mode is None else temporal_mode.lower()
        self.temporal_spa = None
        self.temporal_fre = None
        self.moe_cross = None
        if self.temporal_mode == "gated_conv":
            self.temporal_spa = TemporalGatedConv(
                out_channels // 2, kernel_size=temporal_kernel_size, dropout=temporal_dropout
            )
            self.temporal_fre = TemporalGatedConv(
                out_channels // 2, kernel_size=temporal_kernel_size, dropout=temporal_dropout
            )
        elif self.temporal_mode == "dual_conv":
            self.temporal_spa = TemporalDualConv(
                out_channels // 2, kernel_size=temporal_kernel_size, dropout=temporal_dropout
            )
            self.temporal_fre = TemporalDualConv(
                out_channels // 2, kernel_size=temporal_kernel_size, dropout=temporal_dropout
            )
        elif self.temporal_mode == "dual_conv+moe":
            self.temporal_spa = TemporalGLUConv(
                out_channels // 2, kernel_size=temporal_kernel_size, dropout=temporal_dropout
            )
            self.temporal_fre = TemporalGLUConv(
                out_channels // 2, kernel_size=temporal_kernel_size, dropout=temporal_dropout
            )
            self.moe_cross = MoECrossAttn(
                out_channels // 2, num_heads=4, num_experts=4, top_k=2, dropout=temporal_dropout
            )

    def _compute_change_weight(self, x):
        B, Cin, H, W = x.shape
        C = Cin // 2
        xA = x[:, :C, :, :]
        xB = x[:, C:, :, :]
        if self.select_method == "ratio":
            r = (xB.abs() + self.eps) / (xA.abs() + self.eps)
            w = (r - 1.0).abs()
            w = w.mean(dim=1, keepdim=True)
            w = torch.tanh(w)
        elif self.select_method == "ncc":
            num = (xA * xB).sum(dim=1, keepdim=True)
            den = xA.norm(dim=1, keepdim=True) * xB.norm(dim=1, keepdim=True) + self.eps
            cos = num / den
            w = 0.5 * (1.0 - cos)
        else:
            diff = xB - xA
            num = diff.norm(dim=1, keepdim=True)
            den = xB.norm(dim=1, keepdim=True) + xA.norm(dim=1, keepdim=True) + self.eps
            w = torch.clamp(num / den, 0.0, 1.0)
        if self.smooth_kernel > 1:
            pad = self.smooth_kernel // 2
            w = F.avg_pool2d(w, kernel_size=self.smooth_kernel, stride=1, padding=pad)
        return w

    def forward(self, x):
        x_spa = self.SPU(self.PWC0(x))
        x_fre = self.FPU(self.PWC1(x))
        w = self._compute_change_weight(x)
        w_spa = 1.0 - w
        w_fre = w
        if (self.temporal_spa is not None) and (self.temporal_fre is not None):
            B, Cb, H, W = x_spa.shape
            spa_seq = x_spa.view(B, Cb, H * W).permute(0, 2, 1)
            fre_seq = x_fre.view(B, Cb, H * W).permute(0, 2, 1)
            spa_out = self.temporal_spa(spa_seq)
            fre_out = self.temporal_fre(fre_seq)
            if self.moe_cross is not None:
                concat = torch.cat([spa_out, fre_out], dim=1)
                fused = self.moe_cross(concat)
                spa_out, fre_out = fused.chunk(2, dim=1)
            x_spa = spa_out.permute(0, 2, 1).view(B, Cb, H, W)
            x_fre = fre_out.permute(0, 2, 1).view(B, Cb, H, W)
        out = torch.cat([w_spa * x_spa, w_fre * x_fre], dim=1)
        return self.PWC_o(out)


SFS_Conv = SFT_Conv


class TemporalPhysicalEvolution(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        temporal_mode: str = "dual_conv",
        kernel_size: int = 9,
        dropout: float = 0.0,
        order: float = 0.25,
    ):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.temporal_mode = temporal_mode
        self.diff_conv = conv_3x3(in_channel, in_channel, dropout=dropout)
        self.sft_conv = SFT_Conv(
            in_channel * 2,
            in_channel,
            order=order,
            filter="FrGT",
            temporal_mode=temporal_mode,
            temporal_kernel_size=kernel_size,
            temporal_dropout=dropout,
            dropout=dropout,
        )
        self.fusion_conv = conv_3x3(in_channel * 2, out_channel, dropout=dropout)
        self.output_conv = conv_1x1(out_channel, out_channel, dropout=dropout)

    def forward(self, xA, xB):
        diff_feat = torch.abs(xA - xB)
        diff_feat = self.diff_conv(diff_feat)
        temporal_feat = torch.cat([xA, xB], dim=1)
        lstm_feat = self.sft_conv(temporal_feat)
        fused_feat = torch.cat([diff_feat, lstm_feat], dim=1)
        fused_feat = self.fusion_conv(fused_feat)
        output = self.output_conv(fused_feat)
        return output


class TemporalGatedConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.k = max(3, int(kernel_size))
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim, bias=True)
        self.gate_proj = nn.Linear(dim, dim, bias=True)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=self.k, groups=dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_norm = self.norm(x)
        v = self.in_proj(x_norm)
        g = torch.sigmoid(self.gate_proj(x_norm))
        v_ch = v.transpose(1, 2)
        v_pad = F.pad(v_ch, (self.k - 1, 0))
        y_ch = self.dwconv(v_pad)
        y = y_ch.transpose(1, 2)
        y = y * g
        y = self.out_proj(y)
        y = self.dropout(y)
        return y + x


class TemporalGLUConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 15, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.k = kernel_size
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim * 2)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, groups=dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        v, gate = self.proj(x).chunk(2, dim=-1)
        v = v.transpose(1, 2)
        v = F.pad(v, (self.k - 1, 0))
        v = self.dwconv(v)[..., :v.size(-1)].transpose(1, 2)
        out = v * gate.sigmoid()
        return self.drop(self.out(out)) + x


class TemporalDualConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.k = max(3, int(kernel_size))
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim, bias=True)
        self.mem_proj = nn.Linear(dim, dim, bias=True)
        self.gate_proj = nn.Linear(dim, dim, bias=True)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=self.k, groups=dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_norm = self.norm(x)
        u = F.silu(self.in_proj(x_norm))
        g = torch.sigmoid(self.gate_proj(x_norm))
        x_ch = x_norm.transpose(1, 2)
        x_pad = F.pad(x_ch, (self.k - 1, 0))
        mem_ch = self.dwconv(x_pad)
        mem = F.silu(mem_ch.transpose(1, 2))
        mem = self.mem_proj(mem)
        y = g * u + (1.0 - g) * mem
        y = self.out_proj(y)
        y = self.dropout(y)
        return y + x


class MoEExpert(nn.Module):
    def __init__(self, in_channel, expert_type="general", dropout=0.0):
        super().__init__()
        self.expert_type = expert_type
        if expert_type == "edge":
            self.conv1 = conv_3x3(in_channel, in_channel, dropout=dropout)
            self.conv2 = conv_3x3(in_channel, in_channel, dropout=dropout)
        elif expert_type == "texture":
            self.conv1 = conv_3x3(in_channel, in_channel, dropout=dropout)
            self.conv2 = nn.Conv2d(in_channel, in_channel, 5, padding=2)
        elif expert_type == "object":
            self.conv1 = nn.Conv2d(in_channel, in_channel, 5, padding=2)
            self.conv2 = nn.Conv2d(in_channel, in_channel, 7, padding=3)
        else:
            self.conv1 = conv_3x3(in_channel, in_channel, dropout=dropout)
            self.conv2 = conv_3x3(in_channel, in_channel, dropout=dropout)
        self.relu = nn.ReLU(inplace=False)
        self.norm = nn.BatchNorm2d(in_channel)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.norm(out)
        out = self.drop(out)
        return out


class MoECrossAttn(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.num_experts = num_experts
        self.top_k = top_k
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_experts)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, L, C)
        gate_score = self.gate(x.mean(dim=1))
        gate_topk, indices = torch.topk(gate_score, self.top_k, dim=-1)
        gate_weight = F.softmax(gate_topk, dim=-1)
        expert_out = 0
        for i in range(self.top_k):
            idx = indices[:, i]
            mask = F.one_hot(idx, self.num_experts).float()
            contrib = (gate_weight[:, i:i+1] * mask).unsqueeze(1)
            contrib = contrib.expand(-1, L, -1)
            expert_vals = torch.stack([e(out) for e in self.experts], dim=-1)
            expert_out += (expert_vals * contrib.unsqueeze(2)).sum(dim=-1)
        return self.drop(self.out_proj(expert_out + out))


class SpatialPhysicalChangeFusion(nn.Module):
    def __init__(self, out_channel, num_experts=4, down_ratio=2, dropout=0.0):
        super().__init__()
        self.out_channel = out_channel
        self.num_experts = num_experts
        self.down_ratio = max(1, int(down_ratio))
        self.adapt_layers = nn.ModuleDict({
            '64':  nn.Conv2d(64,  out_channel, 1, bias=False),
            '128': nn.Conv2d(128, out_channel, 1, bias=False),
            '256': nn.Conv2d(256, out_channel, 1, bias=False),
            '512': nn.Conv2d(512, out_channel, 1, bias=False),
        })
        self.q_projs = nn.ModuleList(
            [nn.Conv2d(out_channel, out_channel, 1, bias=False) for _ in range(num_experts)]
        )
        self.k_projs = nn.ModuleList(
            [nn.Conv2d(out_channel, out_channel, 1, bias=False) for _ in range(num_experts)]
        )
        self.v_projs = nn.ModuleList(
            [nn.Conv2d(out_channel, out_channel, 1, bias=False) for _ in range(num_experts)]
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channel * 2, out_channel, 1),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channel, num_experts, 1),
            nn.Softmax(dim=1),
        )
        self.fuse_conv = conv_3x3(out_channel * 2, out_channel, dropout=dropout)
        self.drop = nn.Dropout2d(dropout)

    def _cross_attention(self, q, k, v, target_size):
        B, C, H, W = q.shape
        dH = max(1, H // self.down_ratio)
        dW = max(1, W // self.down_ratio)
        qd = F.interpolate(q, size=(dH, dW), mode='bilinear', align_corners=False)
        kd = F.interpolate(k, size=(dH, dW), mode='bilinear', align_corners=False)
        vd = F.interpolate(v, size=(dH, dW), mode='bilinear', align_corners=False)
        q_seq = qd.reshape(B, C, dH * dW).permute(0, 2, 1)
        k_seq = kd.reshape(B, C, dH * dW)
        v_seq = vd.reshape(B, C, dH * dW).permute(0, 2, 1)
        attn = torch.matmul(q_seq, k_seq) * (C ** -0.5)
        attn = F.softmax(attn, dim=-1)
        ctx = torch.matmul(attn, v_seq)
        ctx = ctx.permute(0, 2, 1).contiguous().reshape(B, C, dH, dW)
        ctx_up = F.interpolate(ctx, size=target_size, mode='bilinear', align_corners=False)
        return ctx_up

    def _adapt_to_out(self, x):
        if x.size(1) == self.out_channel:
            return x
        key = str(x.size(1))
        if key in self.adapt_layers:
            return self.adapt_layers[key](x)
        return self.adapt_layers['64'](x)

    def forward(self, x_small, x_big):
        target_size = x_big.shape[2:]
        x_small_up = F.interpolate(x_small, size=target_size, mode='bilinear', align_corners=False)
        x_small_adapted = self._adapt_to_out(x_small_up)
        x_big_adapted = self._adapt_to_out(x_big)
        combined = torch.cat([x_small_adapted, x_big_adapted], dim=1)
        gate_w = self.gate(combined)
        contexts = []
        for i in range(self.num_experts):
            q = self.q_projs[i](x_big_adapted)
            k = self.k_projs[i](x_small_adapted)
            v = self.v_projs[i](x_small_adapted)
            ctx = self._cross_attention(q, k, v, target_size)
            contexts.append(ctx)
        fused_ctx = torch.zeros_like(contexts[0])
        for i, ctx in enumerate(contexts):
            w = gate_w[:, i:i+1, :, :]
            fused_ctx = fused_ctx + ctx * w
        out = self.fuse_conv(torch.cat([fused_ctx, x_big_adapted], dim=1))
        out = self.drop(out)
        if out.shape == x_big_adapted.shape:
            out = out + x_big_adapted
        if out.shape[2:] != target_size:
            out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
        return out


DDTE = TemporalPhysicalEvolution
MESA = SpatialPhysicalChangeFusion


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16, dropout=0.0):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        out = self.sigmoid(out)
        out = self.drop(out)
        return out


class LightDecoder(nn.Module):
    def __init__(self, in_channel, num_class, layer_num, dropout=0.0):
        super(LightDecoder, self).__init__()
        self.layer_num = layer_num
        self.channel_attention = ChannelAttention(in_channel * layer_num, dropout=dropout)
        self.catconv = conv_3x3(in_channel * layer_num, in_channel, dropout=dropout)
        self.decoder = nn.Conv2d(in_channel, num_class, 1)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x1, x2, x3, x4):
        x2 = F.interpolate(x2, scale_factor=2, mode="bilinear")
        x3 = F.interpolate(x3, scale_factor=4, mode="bilinear")
        x4 = F.interpolate(x4, scale_factor=8, mode="bilinear") if self.layer_num == 4 else None
        if self.layer_num == 4:
            x = torch.cat([x1, x2, x3, x4], dim=1)
        else:
            x = torch.cat([x1, x2, x3], dim=1)
        out = self.channel_attention(x) * x
        out = F.relu(out + x)
        out = self.catconv(out)
        out = self.drop(out)
        out = self.decoder(out)
        return out


class SFTE(nn.Module):
    def __init__(self, num_class=2, transform_feat=64, layer_num=4, dropout=0.0):
        super().__init__()
        self.layer_num = layer_num
        self.transform_feat = transform_feat
        self.enhanced_DDTE1 = DDTE(64,  transform_feat, dropout=dropout)
        self.enhanced_DDTE2 = DDTE(128, transform_feat, dropout=dropout)
        self.enhanced_DDTE3 = DDTE(256, transform_feat, dropout=dropout)
        self.enhanced_DDTE4 = DDTE(512, transform_feat, dropout=dropout)
        self.moe_sff1 = MESA(transform_feat, dropout=dropout)
        self.moe_sff2 = MESA(transform_feat, dropout=dropout)
        self.lightdecoder = LightDecoder(transform_feat, num_class, layer_num, dropout=dropout)

    def forward(self, x):
        featuresA, featuresB = x
        xA1, xA2, xA3, xA4 = featuresA
        xB1, xB2, xB3, xB4 = featuresB
        x1 = self.enhanced_DDTE1(xA1, xB1)
        x2 = self.enhanced_DDTE2(xA2, xB2)
        x3 = self.enhanced_DDTE3(xA3, xB3)
        x4 = self.enhanced_DDTE4(xA4, xB4)
        xlast = x4
        x1_new = self.moe_sff1(xlast, x1)
        x2_new = self.moe_sff2(xlast, x2)
        output = self.lightdecoder(x1_new, x2_new, x3, x4)
        output = F.interpolate(output, scale_factor=4, mode="bilinear")
        return output


class SFTEComplete(nn.Module):
    def __init__(
        self,
        num_class=2,
        transform_feat=64,
        layer_num=4,
        backbone='resnet18',
        dropout=0.0,
    ):
        super(SFTEComplete, self).__init__()
        if backbone == 'resnet18':
            try:
                from .backbone import ResNet18
            except ImportError:
                from backbone import ResNet18
            self.backbone = ResNet18(
                output_stride=16, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3
            )
        elif backbone == 'resnet34':
            try:
                from .backbone import ResNet34
            except ImportError:
                from backbone import ResNet34
            self.backbone = ResNet34(
                output_stride=16, BatchNorm=nn.BatchNorm2d, pretrained=True, in_c=3
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.adapt1 = nn.Conv2d(32, 64,  1)
        self.adapt2 = nn.Conv2d(32, 128, 1)
        self.adapt3 = nn.Conv2d(32, 256, 1)
        self.adapt4 = nn.Conv2d(32, 512, 1)
        self.sfte = SFTE(num_class, transform_feat, layer_num, dropout=dropout)

    def extract_features(self, x):
        features = self.backbone(x)
        if isinstance(features, (list, tuple)) and len(features) == 3:
            out_s16, out_s8, out_s4 = features
            feat1 = self.adapt1(out_s4)
            feat2 = self.adapt2(out_s8)
            feat3 = self.adapt3(out_s16)
            feat4_size = (out_s16.shape[-2] // 2, out_s16.shape[-1] // 2)
            feat4 = self.adapt4(
                F.interpolate(out_s16, size=feat4_size, mode='bilinear', align_corners=False)
            )
            return [feat1, feat2, feat3, feat4]
        else:
            raise ValueError(
                f"Unexpected backbone output format: {type(features)}, "
                f"length: {len(features) if hasattr(features, '__len__') else 'N/A'}"
            )

    def forward(self, imgA, imgB):
        features_A = self.extract_features(imgA)
        features_B = self.extract_features(imgB)
        output = self.sfte((features_A, features_B))
        return output
