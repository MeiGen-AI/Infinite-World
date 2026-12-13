"""Jittor port of the Wan2.1 causal video VAE used by Infinite-World."""

import os

import jittor as jt
from jittor import nn

from .ops import Conv3d, Dropout, Identity, nearest_upsample_2x, slice_tail

CACHE_T = 2


class CausalConv3d(Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pad = self.padding
        # PyTorch F.pad order: (Wl, Wr, Hl, Hr, Tl, Tr)
        self._padding = (pad[2], pad[2], pad[1], pad[1], 2 * pad[0], 0)
        self.padding = (0, 0, 0)

    def execute(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            x = jt.concat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = jt.nn.pad(x, padding)
        return super().execute(x)


class RMS_norm(jt.nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        self.channel_first = channel_first
        self.scale = dim ** 0.5
        shape = (dim, 1, 1, 1) if not images else (dim, 1, 1)
        self.gamma = jt.ones(shape)
        self.bias = jt.zeros(shape) if bias else 0.0

    def execute(self, x):
        dims = 1 if self.channel_first else -1
        norm = jt.sqrt((x * x).sum(dim=dims, keepdims=True) + 1e-12)
        return x / norm * self.scale * self.gamma + self.bias


class _Upsample2x(jt.nn.Module):
    def execute(self, x):
        return nearest_upsample_2x(x)


class _ZeroPad2d(jt.nn.Module):
    def execute(self, x):
        return jt.nn.pad(x, (0, 1, 0, 1))


class Resample(jt.nn.Module):
    def __init__(self, dim, mode):
        assert mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d',
                        'downsample3d')
        self.dim = dim
        self.mode = mode
        self.time_conv = None
        if mode == 'upsample2d':
            self.resample = nn.Sequential(
                _Upsample2x(), nn.Conv2d(dim, dim // 2, 3, padding=1))
        elif mode == 'upsample3d':
            self.resample = nn.Sequential(
                _Upsample2x(), nn.Conv2d(dim, dim // 2, 3, padding=1))
            self.time_conv = CausalConv3d(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == 'downsample2d':
            self.resample = nn.Sequential(
                _ZeroPad2d(), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == 'downsample3d':
            self.resample = nn.Sequential(
                _ZeroPad2d(), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = Identity()

    def execute(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.shape
        if self.mode == 'upsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = 'Rep'
                    feat_idx[0] += 1
                else:
                    cache_x = slice_tail(x, CACHE_T).clone()
                    cache = feat_cache[idx]
                    if cache_x.shape[2] < 2 and cache is not None \
                            and not isinstance(cache, str):
                        cache_x = jt.concat([
                            cache[:, :, -1, :, :].unsqueeze(2),
                            cache_x], dim=2)
                    if cache_x.shape[2] < 2 and cache is not None \
                            and isinstance(cache, str):
                        cache_x = jt.concat([jt.zeros_like(cache_x), cache_x],
                                            dim=2)
                    if isinstance(cache, str):
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, cache)
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = jt.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.reshape(b, t, *x.shape[1:]).permute(0, 2, 1, 3, 4)
        if self.mode == 'downsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = slice_tail(x, 1).clone()
                    x = self.time_conv(jt.concat(
                        [slice_tail(feat_cache[idx], 1), x], dim=2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


class ResidualBlock(jt.nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False), nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False), nn.SiLU(), Dropout(),
            CausalConv3d(out_dim, out_dim, 3, padding=1))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) \
            if in_dim != out_dim else Identity()

    def execute(self, x, feat_cache=None, feat_idx=[0]):
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = slice_tail(x, CACHE_T).clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = jt.concat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2),
                        cache_x], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(jt.nn.Module):
    def __init__(self, dim):
        self.dim = dim
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def execute(self, x):
        identity = x
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.norm(x)
        qkv = self.to_qkv(x).reshape(b * t, 1, c * 3, -1) \
            .permute(0, 1, 3, 2).chunk(3, dim=-1)
        q, k, v = [u.transpose(1, 2) for u in qkv]  # [bt, hw, 1, c]
        from .ops import attention
        y = attention(q, k, v).transpose(1, 2).squeeze(1) \
            .transpose(1, 2).reshape(b * t, c, h, w)
        y = self.proj(y)
        y = y.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return y + identity


class Encoder3d(jt.nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2, attn_scales=[], temperal_downsample=[True, True, False],
                 dropout=0.0):
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = 'downsample3d' if temperal_downsample[i] else 'downsample2d'
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout), AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout))

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1))

    def execute(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = slice_tail(x, CACHE_T).clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = jt.concat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x],
                    dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = slice_tail(x, CACHE_T).clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = jt.concat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x],
                        dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Decoder3d(jt.nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2, attn_scales=[], temperal_upsample=[False, True, True],
                 dropout=0.0):
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout), AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout))

        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i in (1, 2, 3):
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = 'upsample3d' if temperal_upsample[i] else 'upsample2d'
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, 3, 3, padding=1))

    def execute(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = slice_tail(x, CACHE_T).clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = jt.concat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x],
                    dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = slice_tail(x, CACHE_T).clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = jt.concat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x],
                        dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def count_conv3d(model):
    return sum(1 for m in model.modules() if isinstance(m, CausalConv3d))


class WanVAE_(jt.nn.Module):
    def __init__(self, dim=128, z_dim=4, dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2, attn_scales=[], temperal_downsample=[True, True, False],
                 dropout=0.0):
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]

        self.encoder = Encoder3d(dim, z_dim * 2, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_downsample, dropout)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_upsample, dropout)
        self._init_cache()

    def _init_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def clear_cache(self):
        self._init_cache()

    def encode(self, x, scale):
        self.clear_cache()
        t = x.shape[2]
        iter_ = 1 + (t - 1) // 4
        out = None
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(x[:, :, :1, :, :],
                                   feat_cache=self._enc_feat_map,
                                   feat_idx=self._enc_conv_idx)
            else:
                out_ = self.encoder(x[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :],
                                    feat_cache=self._enc_feat_map,
                                    feat_idx=self._enc_conv_idx)
                out = jt.concat([out, out_], 2)
        mu, log_var = jt.chunk(self.conv1(out), 2, dim=1)
        mean, std = scale
        mu = (mu - mean.reshape(1, self.z_dim, 1, 1, 1)) * \
            std.reshape(1, self.z_dim, 1, 1, 1)
        self.clear_cache()
        return mu

    def decode(self, z, scale):
        self.clear_cache()
        mean, std = scale
        z = z / std.reshape(1, self.z_dim, 1, 1, 1) + \
            mean.reshape(1, self.z_dim, 1, 1, 1)
        iter_ = z.shape[2]
        x = self.conv2(z)
        out = None
        for i in range(iter_):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(x[:, :, i:i + 1, :, :],
                                   feat_cache=self._feat_map,
                                   feat_idx=self._conv_idx)
            else:
                out_ = self.decoder(x[:, :, i:i + 1, :, :],
                                    feat_cache=self._feat_map,
                                    feat_idx=self._conv_idx)
                out = jt.concat([out, out_], 2)
        self.clear_cache()
        return out


VAE_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
]
VAE_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
]


def _video_vae(z_dim=16, dim=96,
               temperal_downsample=[False, True, True]):
    return WanVAE_(dim=dim, z_dim=z_dim, dim_mult=[1, 2, 4, 4],
                   num_res_blocks=2, attn_scales=[],
                   temperal_downsample=temperal_downsample, dropout=0.0)


class WanVAE:
    def __init__(self, vae_pth, dtype='float32', device=None):
        import numpy as np
        self.dtype = dtype
        self.mean = jt.array(np.array(VAE_MEAN, dtype='float32'))
        self.std = jt.array(np.array(VAE_STD, dtype='float32'))
        self.scale = [self.mean, 1.0 / self.std]

        self.model = _video_vae(z_dim=16)
        if str(vae_pth).endswith('.npz'):
            weights = np.load(vae_pth)
            self.model.load_state_dict(dict(weights))
            weights.close()
        else:
            from .utils import load_state_dict_checked, load_torch_state_dict
            load_state_dict_checked(self.model, load_torch_state_dict(vae_pth))

    def encode_batch(self, videos):
        return self.model.encode(videos, self.scale)

    def decode_batch(self, zs):
        return jt.clamp(self.model.decode(zs, self.scale), -1, 1)


class WanVAEModelWrapper(jt.nn.Module):
    """Mirror of infworld.vae.WanVAEModelWrapper."""

    def __init__(self, vae_pth, patch_size=(4, 8, 8)):
        self.module = WanVAE(vae_pth=vae_pth)
        self.out_channels = 16
        self.patch_size = patch_size

    def encode(self, x):
        if len(x.shape) == 4:
            x = x.reshape(x.shape[0], x.shape[1], 1, x.shape[2], x.shape[3])
        return self.module.encode_batch(x)

    def decode(self, x):
        if len(x.shape) == 4:
            x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        return self.module.decode_batch(x)

    def get_latent_size(self, input_size):
        latent_size = []
        for i in range(3):
            if i == 0:
                latent_size.append(1 + (input_size[i] - 1) // self.patch_size[i])
            else:
                assert input_size[i] % self.patch_size[i] == 0
                latent_size.append(input_size[i] // self.patch_size[i])
        return latent_size
