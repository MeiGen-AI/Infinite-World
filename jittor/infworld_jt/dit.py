"""Jittor port of the Infinite-World action-conditioned DiT (WanModel)."""

import math

import jittor as jt
import numpy as np

from .ops import Conv3d, Conv1d, attention, sinusoidal_embedding_1d, \
    rope_tables, slice_tail


class GELUTanh(jt.nn.Module):
    def execute(self, x):
        return 0.5 * x * (1.0 + jt.tanh(
            0.7978845608028654 * (x + 0.044715 * x * x * x)))


class WanLayerNorm(jt.nn.Module):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        self.dim = dim
        self.eps = eps
        self.weight = jt.ones((dim,)) if elementwise_affine else None
        self.bias = jt.zeros((dim,)) if elementwise_affine else None

    def execute(self, x):
        mean = x.mean(dim=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdims=True)
        y = (x - mean) / jt.sqrt(var + self.eps)
        if self.weight is not None:
            y = y * self.weight + self.bias
        return y


class WanRMSNorm(jt.nn.Module):
    def __init__(self, dim, eps=1e-5):
        self.dim = dim
        self.eps = eps
        self.weight = jt.ones((dim,))

    def execute(self, x):
        norm = jt.sqrt((x * x).mean(dim=-1, keepdims=True) + self.eps)
        return x / norm * self.weight


class Identity(jt.nn.Module):
    def execute(self, x):
        return x


class Dropout(jt.nn.Module):
    def execute(self, x):
        return x


class RoPE3D:
    """3D RoPE tables for one head-dim (matches rope_params/rope_apply)."""

    def __init__(self, head_dim, max_seq_len=1024):
        d = head_dim
        self.parts = (d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6))
        self.cos = []
        self.sin = []
        for p in self.parts:
            c, s = rope_tables(p, max_seq_len)
            self.cos.append(c)
            self.sin.append(s)
        self._cache = {}

    def build(self, f, h, w):
        key = (f, h, w)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        cs = []
        ss = []
        dims = (f, h, w)
        for axis, n in enumerate(dims):
            c = self.cos[axis][:n]
            s = self.sin[axis][:n]
            shape = [1, 1, 1, c.shape[1]]
            shape[axis] = n
            cs.append(np.broadcast_to(c.reshape(shape), (f, h, w, c.shape[1])))
            ss.append(np.broadcast_to(s.reshape(shape), (f, h, w, s.shape[1])))
        cos = np.concatenate(cs, axis=-1).reshape(f * h * w, 1, -1)
        sin = np.concatenate(ss, axis=-1).reshape(f * h * w, 1, -1)
        out = (jt.array(np.ascontiguousarray(cos)),
               jt.array(np.ascontiguousarray(sin)))
        if len(self._cache) > 16:
            self._cache.clear()
        self._cache[key] = out
        return out


def _rope_apply(x, cos, sin):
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


class WanSelfAttention(jt.nn.Module):
    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        self.q = jt.nn.Linear(dim, dim)
        self.k = jt.nn.Linear(dim, dim)
        self.v = jt.nn.Linear(dim, dim)
        self.o = jt.nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else Identity()

    def execute(self, x, cos, sin, num_c=0):
        b, s = x.shape[0], x.shape[1]
        n, d = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).reshape(b, s, n, d)
        k = self.norm_k(self.k(x)).reshape(b, s, n, d)
        v = self.v(x).reshape(b, s, n, d)

        q = _rope_apply(q, cos, sin)
        k = _rope_apply(k, cos, sin)

        if num_c > 0 and num_c < s:
            y = attention(q[:, num_c:], k, v, half=True)
        else:
            y = attention(q, k, v, half=True)
        y = y.reshape(b, s if num_c == 0 else s - num_c, n * d)
        return self.o(y)


class WanT2VCrossAttention(jt.nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps

        self.q = jt.nn.Linear(dim, dim)
        self.k = jt.nn.Linear(dim, dim)
        self.v = jt.nn.Linear(dim, dim)
        self.o = jt.nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def execute(self, x, context):
        b, n, d = x.shape[0], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).reshape(b, -1, n, d)
        k = self.norm_k(self.k(context)).reshape(b, -1, n, d)
        v = self.v(context).reshape(b, -1, n, d)
        y = attention(q, k, v, half=True)
        return self.o(y.reshape(b, -1, n * d))


class WanAttentionBlock(jt.nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, qk_norm=True,
                 cross_attn_norm=False, eps=1e-6):
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, qk_norm, eps)
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) \
            if cross_attn_norm else Identity()
        self.cross_attn = WanT2VCrossAttention(dim, num_heads, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = jt.nn.Sequential(
            jt.nn.Linear(dim, ffn_dim), GELUTanh(),
            jt.nn.Linear(ffn_dim, dim))
        self.modulation = jt.randn((1, 6, dim)) / dim ** 0.5

    def execute(self, x, e, e_no_noise, context, num_c, cos, sin):
        e = (self.modulation + e).chunk(6, dim=1)
        e_no_noise = (self.modulation + e_no_noise).chunk(6, dim=1)

        hist, noisy = x[:, :num_c], x[:, num_c:]

        y = self.self_attn(
            self.norm1(hist) * (1 + e_no_noise[1]) + e_no_noise[0],
            cos[:num_c], sin[:num_c])
        hist = hist + y * e_no_noise[2]

        y = self.self_attn(
            self.norm1(x) * (1 + e[1]) + e[0], cos, sin, num_c=num_c)
        noisy = noisy + y * e[2]

        x = jt.concat([hist, noisy], dim=1)

        x = x + self.cross_attn(self.norm3(x), context)
        hist, noisy = x[:, :num_c], x[:, num_c:]

        y = self.ffn(self.norm2(noisy) * (1 + e[4]) + e[3])
        noisy = noisy + y * e[5]

        y = self.ffn(self.norm2(hist) * (1 + e_no_noise[4]) + e_no_noise[3])
        hist = hist + y * e_no_noise[5]

        return jt.concat([hist, noisy], dim=1)


class Head(jt.nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        out_dim = int(np.prod(patch_size)) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = jt.nn.Linear(dim, out_dim)
        self.modulation = jt.randn((1, 2, dim)) / dim ** 0.5

    def execute(self, x, e):
        e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + e[1]) + e[0])


class ActionEncoder(jt.nn.Module):
    def __init__(self, vocab_size=10, embed_dim=256, hidden_dim=512,
                 out_dim=1536):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        self.embedding_move = jt.nn.Embedding(vocab_size, embed_dim)
        self.embedding_view = jt.nn.Embedding(vocab_size, embed_dim)
        self.encode_1 = jt.nn.Sequential(
            Conv1d(embed_dim * 2, hidden_dim, 3, stride=2, padding=1),
            jt.nn.GroupNorm(2, hidden_dim),
            jt.nn.ReLU())
        self.encode_2 = jt.nn.Sequential(
            Conv1d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            jt.nn.GroupNorm(2, hidden_dim),
            jt.nn.ReLU())
        self.proj = jt.nn.Linear(hidden_dim, out_dim)

    def execute(self, move, view):
        x_move = self.embedding_move(move).transpose(1, 2)
        x_view = self.embedding_view(view).transpose(1, 2)
        x = jt.concat([x_move, x_view], dim=1)
        x = self.encode_2(self.encode_1(x))
        x = x.transpose(1, 2)
        return self.proj(x)


class ResnetBlock3D(jt.nn.Module):
    def __init__(self, in_channels, out_channels=None, eps=1e-6):
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = jt.nn.GroupNorm(32, in_channels, eps=eps)
        self.conv1 = Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm2 = jt.nn.GroupNorm(32, out_channels, eps=eps)
        self.dropout = Dropout()
        self.conv2 = Conv3d(out_channels, out_channels, 3, padding=1)
        self.nonlinearity = jt.nn.SiLU()
        self.shortcut = Conv3d(in_channels, out_channels, 1) \
            if in_channels != out_channels else Identity()

    def execute(self, x):
        h = self.nonlinearity(self.norm1(x))
        h = self.conv1(h)
        h = self.nonlinearity(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.shortcut(x)


class TemporalDownsample(jt.nn.Module):
    def __init__(self, channels):
        self.conv = Conv3d(channels, channels, 3, stride=(2, 1, 1),
                           padding=(1, 1, 1))

    def execute(self, x):
        return self.conv(x)


class WanEncoderAttentionBlock(jt.nn.Module):
    def __init__(self, dim, num_heads=8, eps=1e-6):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn = WanSelfAttention(dim, num_heads, qk_norm=True, eps=eps)
        self.norm = WanLayerNorm(dim, eps)
        self.rope = RoPE3D(self.head_dim)

    def execute(self, x):
        b, c, t, h, w = x.shape
        x_in = x.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c)
        x_norm = self.norm(x_in)
        cos, sin = self.rope.build(t, h, w)
        x_out = self.attn(x_norm, cos, sin)
        x_out = x_in + x_out
        return x_out.reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3)


class TemporalLatentEncoder(jt.nn.Module):
    def __init__(self, in_channels=16, hidden_dim=256, num_heads=8):
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.conv_in = Conv3d(in_channels, hidden_dim, 3, padding=1)
        self.down_block1 = jt.nn.Sequential(
            ResnetBlock3D(hidden_dim, hidden_dim),
            ResnetBlock3D(hidden_dim, hidden_dim),
            TemporalDownsample(hidden_dim))
        self.down_block2 = jt.nn.Sequential(
            ResnetBlock3D(hidden_dim, hidden_dim),
            ResnetBlock3D(hidden_dim, hidden_dim),
            TemporalDownsample(hidden_dim))
        self.mid_block = jt.nn.Sequential(
            ResnetBlock3D(hidden_dim, hidden_dim),
            WanEncoderAttentionBlock(hidden_dim, num_heads),
            ResnetBlock3D(hidden_dim, hidden_dim))
        self.norm_out = jt.nn.GroupNorm(32, hidden_dim, eps=1e-6)
        self.act_out = jt.nn.SiLU()
        self.conv_out = Conv3d(hidden_dim, in_channels, 3, padding=1)

    def execute(self, x):
        x = self.conv_in(x)
        x = self.down_block1(x)
        x = self.down_block2(x)
        x = self.mid_block(x)
        x = self.act_out(self.norm_out(x))
        return self.conv_out(x)


class WanModel(jt.nn.Module):
    def __init__(self, patch_size=(1, 2, 2), model_max_length=512,
                 in_channels=16, dim=1536, ffn_dim=8960, freq_dim=256,
                 caption_channels=4096, out_channels=16, num_heads=12,
                 num_layers=30, qk_norm=True, cross_attn_norm=True,
                 eps=1e-6, use_convenc=True):
        self.patch_size = patch_size
        self.model_max_length = model_max_length
        self.in_channels = in_channels
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.caption_channels = caption_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.qk_norm = qk_norm
        self.eps = eps

        self.patch_embedding = Conv3d(in_channels, dim, patch_size,
                                      stride=patch_size)
        self.text_embedding = jt.nn.Sequential(
            jt.nn.Linear(caption_channels, dim), GELUTanh(),
            jt.nn.Linear(dim, dim))
        self.time_embedding = jt.nn.Sequential(
            jt.nn.Linear(freq_dim, dim), jt.nn.SiLU(),
            jt.nn.Linear(dim, dim))
        self.time_projection = jt.nn.Sequential(
            jt.nn.SiLU(), jt.nn.Linear(dim, dim * 6))
        self.action_encoder = ActionEncoder()
        self.latent_encoder = TemporalLatentEncoder() if use_convenc else None
        self.blocks = jt.nn.Sequential(*[
            WanAttentionBlock(dim, ffn_dim, num_heads, qk_norm,
                              cross_attn_norm, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_channels, patch_size, eps)
        self.rope = RoPE3D(dim // num_heads)

    def _encode_condition(self, image_cond):
        TARGET_T_MID = 80
        W_IN = 64
        W_OUT_PER_CHUNK = W_IN // 4
        TARGET_N_CHUNKS = 5
        T_in = image_cond.shape[2]
        if T_in <= TARGET_T_MID:
            return self.latent_encoder(image_cond)
        S = max(1, math.floor((T_in - W_IN) / (TARGET_N_CHUNKS - 1)))
        chunks = []
        for i in range(TARGET_N_CHUNKS):
            start = i * S
            chunk = image_cond[:, :, start:start + W_IN, :, :]
            padding_len = W_IN - chunk.shape[2]
            if padding_len > 0:
                chunk = jt.nn.pad(chunk, (0, 0, 0, 0, 0, padding_len))
            encoded = self.latent_encoder(chunk)
            chunks.append(encoded[:, :, :W_OUT_PER_CHUNK, :, :])
        image_cond = jt.concat(chunks, dim=2)
        if image_cond.shape[2] > 20:
            image_cond = self.latent_encoder(image_cond)
        return image_cond

    def execute(self, x, t, y, y_mask=None, image_cond=None, move=None,
                view=None, x_ignore_mask=None, clip_fea=None):
        B, _, T, H, W = x.shape
        dtype = self.patch_embedding.weight.dtype

        loc_mem = slice_tail(image_cond, 1)
        image_cond = self._encode_condition(image_cond)
        image_cond = jt.concat((image_cond, loc_mem), dim=2)

        x = jt.concat((image_cond, x), dim=2)
        T_all = x.shape[2]

        mask = jt.ones((B, T_all, H, W))
        mask = jt.concat([mask[:, :T_all - T], jt.zeros((B, T, H, W))], dim=1)
        mask = mask.unsqueeze(1).expand((B, 4, T_all, H, W))
        x = jt.concat((x, mask), dim=1)

        T_cond = image_cond.shape[2]
        Hg, Wg = H // self.patch_size[1], W // self.patch_size[2]
        num_c = (T_cond // self.patch_size[0]) * Hg * Wg

        x = self.patch_embedding(x)

        action_embedding = self.action_encoder(
            move[:, -81:], view[:, -81:]).permute(0, 2, 1) \
            .unsqueeze(-1).unsqueeze(-1)
        pad_shape = list(action_embedding.shape)
        pad_shape[2] = T_cond
        padding = jt.zeros(pad_shape)
        action_embedding = jt.concat((padding, action_embedding), dim=2)
        action_embedding = action_embedding[
            :, :, action_embedding.shape[2] - T_all:]
        x = x + action_embedding

        x = x.reshape(B, self.dim, T_all * Hg * Wg)
        x = x.transpose(1, 2)

        t = t.astype(dtype)
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).astype(dtype))
        e0 = self.time_projection(e).reshape(B, 6, self.dim)
        e_no_noise = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, jt.zeros_like(t)).astype(dtype))
        e0_no_noise = self.time_projection(e_no_noise).reshape(B, 6, self.dim)

        y = y[:, 0]
        y = y * y_mask.astype(y.dtype)[..., None]
        context = self.text_embedding(y)

        cos, sin = self.rope.build(T_all, Hg, Wg)
        for block in self.blocks:
            x = block(x, e0, e0_no_noise, context, num_c, cos, sin)

        x = self.head(x, e)
        return self.unpatchify(x, T_all, Hg, Wg)

    def unpatchify(self, x, F, Hg, Wg):
        c = self.out_channels
        pt, ph, pw = self.patch_size
        out = []
        for u in x:
            u = u[:F * Hg * Wg].reshape(F, Hg, Wg, pt, ph, pw, c)
            u = u.permute(6, 0, 3, 1, 4, 2, 5)
            out.append(u.reshape(c, F * pt, Hg * ph, Wg * pw))
        return jt.stack(out)
