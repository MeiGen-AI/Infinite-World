"""Shared Jittor building blocks for the Infinite-World port.

All tensors follow the original PyTorch layout [B, C, T, H, W] unless noted.
"""

import math
import os

import jittor as jt


def _triple(v):
    if isinstance(v, int):
        return (v, v, v)
    return tuple(v)


def slice_tail(x, n):
    """x[:, :, -n:, :, :]; Jittor rejects negative-start slices for T < n."""
    t = x.shape[2]
    return x[:, :, max(0, t - n):, :, :]


class Conv3d(jt.nn.Module):
    """Conv3d with the same weight layout ([O, I, Kd, Kh, Kw]) as PyTorch."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.dilation = _triple(dilation)
        self.groups = groups
        self.weight = jt.zeros((out_channels, in_channels // groups,
                                *self.kernel_size))
        self.bias = jt.zeros((out_channels,)) if bias else None

    def execute(self, x):
        return jt.nn.conv3d(x, self.weight, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)


class Conv1d(jt.nn.Module):
    """Conv1d with PyTorch's [O, I, K] weight layout."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight = jt.zeros((out_channels, in_channels // groups,
                                kernel_size))
        self.bias = jt.zeros((out_channels,)) if bias else None

    def execute(self, x):
        x = x.unsqueeze(-1)
        w = self.weight.unsqueeze(-1)
        y = jt.nn.conv2d(x, w, self.bias, (self.stride, 1),
                         (self.padding, 0), (self.dilation, 1), self.groups)
        return y.squeeze(-1)


class Dropout(jt.nn.Module):
    """Inference-time no-op that keeps checkpoint indices aligned."""

    def execute(self, x):
        return x


class Identity(jt.nn.Module):
    def execute(self, x):
        return x


def nearest_upsample_2x(x):
    """Nearest-neighbour 2x upsample for [N, C, H, W]."""
    n, c, h, w = x.shape
    y = jt.stack([x, x], dim=3)          # [N, C, H, 2, W]
    y = jt.stack([y, y], dim=5)          # [N, C, H, 2, W, 2]
    return y.reshape(n, c, h * 2, w * 2)


_ATTN_BUDGET = int(os.environ.get("INFWORLD_ATTN_BUDGET", 1 << 28))
_ATTN_FP16 = os.environ.get("INFWORLD_ATTN_FP16", "1") != "0"


def attention(q, k, v, mask=None, scale=None, half=None):
    """Exact attention with query chunking to bound peak memory.

    q: [B, Lq, H, D], k/v: [B, Lk, H, D], mask: broadcastable to [B, H, Lq, Lk].
    On CUDA the score/value products run on tensor cores in fp16 (like the
    original bf16 flash-attention), while softmax stays in fp32.
    """
    b, lq, h, d = q.shape
    lk = k.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    if half is None:
        half = _ATTN_FP16
    chunk = max(1, min(lq, _ATTN_BUDGET // max(1, h * lk)))

    if half and jt.flags.use_cuda:
        qh = q.astype('float16').permute(0, 2, 1, 3)   # [B, H, Lq, D]
        kh = k.astype('float16').permute(0, 2, 3, 1)   # [B, H, D, Lk]
        vh = v.astype('float16').permute(0, 2, 1, 3)   # [B, H, Lk, D]
        outs = []
        for s in range(0, lq, chunk):
            score = jt.matmul(qh[:, :, s:s + chunk], kh).float() * scale
            if mask is not None:
                m = mask
                if m.ndim == 4 and m.shape[2] == lq:
                    m = m[:, :, s:s + chunk]
                score = score + m
            prob = jt.nn.softmax(score, dim=-1).astype('float16')
            outs.append(jt.matmul(prob, vh))
        y = jt.concat(outs, dim=2).permute(0, 2, 1, 3)
        return y.astype(q.dtype)

    outs = []
    for s in range(0, lq, chunk):
        qc = q[:, s:s + chunk]
        score = jt.linalg.einsum('blhd,bshd->bhls', qc, k) * scale
        if mask is not None:
            score = score + mask
        prob = jt.nn.softmax(score, dim=-1)
        outs.append(jt.linalg.einsum('bhls,bshd->blhd', prob, v))
    return jt.concat(outs, dim=1)


def rope_tables(dim, max_seq_len=1024, theta=10000.0):
    """cos/sin tables [max_seq_len, dim // 2] as numpy float32."""
    import numpy as np
    j = np.arange(0, dim, 2, dtype=np.float64) / dim
    inv = 1.0 / np.power(theta, j)
    angles = np.outer(np.arange(max_seq_len, dtype=np.float64), inv)
    return np.cos(angles).astype('float32'), np.sin(angles).astype('float32')


def rope_apply(x, cos, sin):
    """Rotate [B, S, N, D] using cos/sin of shape [S, 1, D // 2]."""
    b, s, n, d = x.shape
    half = d // 2
    pairs = x.reshape(b, s, n, half, 2)
    xr = pairs[:, :, :, :, 0]
    xi = pairs[:, :, :, :, 1]
    cos = cos.reshape(1, s, 1, half)
    sin = sin.reshape(1, s, 1, half)
    real = xr * cos - xi * sin
    imag = xr * sin + xi * cos
    return jt.stack([real, imag], dim=-1).reshape(b, s, n, d)


def sinusoidal_embedding_1d(dim, position):
    """position: [B] float -> [B, dim]."""
    import numpy as np
    half = dim // 2
    inv = np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    inv = jt.array(inv.astype('float32')).reshape(1, half)
    sinusoid = position.reshape(-1, 1) * inv
    return jt.concat([jt.cos(sinusoid), jt.sin(sinusoid)], dim=1)


def time_transform(t, shift=5.0, num_timesteps=1000):
    t = t / num_timesteps
    t = shift * t / (1 + (shift - 1) * t)
    return t * num_timesteps
