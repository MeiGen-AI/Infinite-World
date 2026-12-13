"""Jittor port of the umT5-XXL text encoder used by Infinite-World."""

import html
import logging
import math
import os
import string

import jittor as jt
import numpy as np

from .ops import attention


def basic_clean(text):
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    import regex as re
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


class _Linear(jt.nn.Module):
    def __init__(self, in_features, out_features, bias=False):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = jt.zeros((out_features, in_features))
        self.bias = jt.zeros((out_features,)) if bias else None

    def execute(self, x):
        y = jt.matmul(x, self.weight.transpose(0, 1))
        if self.bias is not None:
            y = y + self.bias
        return y


class _Embedding(jt.nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = jt.zeros((num_embeddings, embedding_dim))

    def execute(self, x):
        return self.weight[x]


class Dropout(jt.nn.Module):
    def execute(self, x):
        return x


class GELU(jt.nn.Module):
    def execute(self, x):
        # x**3.0 is NaN for negative x in Jittor (pow via exp/log).
        return 0.5 * x * (1.0 + jt.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


class T5LayerNorm(jt.nn.Module):
    def __init__(self, dim, eps=1e-6):
        self.dim = dim
        self.eps = eps
        self.weight = jt.ones((dim,))

    def execute(self, x):
        norm = jt.sqrt((x * x).mean(dim=-1, keepdims=True) + self.eps)
        return self.weight * (x / norm)


class T5Attention(jt.nn.Module):
    def __init__(self, dim, dim_attn, num_heads, dropout=0.1):
        assert dim_attn % num_heads == 0
        self.dim = dim
        self.dim_attn = dim_attn
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads

        self.q = _Linear(dim, dim_attn)
        self.k = _Linear(dim, dim_attn)
        self.v = _Linear(dim, dim_attn)
        self.o = _Linear(dim_attn, dim)
        self.dropout = Dropout()

    def execute(self, x, context=None, mask=None, pos_bias=None):
        context = x if context is None else context
        b, n, c = x.shape[0], self.num_heads, self.head_dim

        q = self.q(x).view(b, -1, n, c)
        k = self.k(context).view(b, -1, n, c)
        v = self.v(context).view(b, -1, n, c)

        attn_bias = jt.zeros((b, n, q.shape[1], k.shape[1]))
        if pos_bias is not None:
            attn_bias = attn_bias + pos_bias
        if mask is not None:
            assert mask.ndim in [2, 3]
            if mask.ndim == 2:
                m = mask.view(b, 1, 1, -1)
            else:
                m = mask.unsqueeze(1)
            attn_bias = attn_bias + (1.0 - m) * np.finfo('float32').min

        y = attention(q, k, v, mask=attn_bias, scale=1.0)
        y = y.reshape(b, -1, n * c)
        y = self.o(y)
        return self.dropout(y)


class T5FeedForward(jt.nn.Module):
    def __init__(self, dim, dim_ffn, dropout=0.1):
        self.dim = dim
        self.dim_ffn = dim_ffn
        self.gate = jt.nn.Sequential(_Linear(dim, dim_ffn), GELU())
        self.fc1 = _Linear(dim, dim_ffn)
        self.fc2 = _Linear(dim_ffn, dim)
        self.dropout = Dropout()

    def execute(self, x):
        x = self.fc1(x) * self.gate(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


class T5RelativeEmbedding(jt.nn.Module):
    def __init__(self, num_buckets, num_heads, bidirectional, max_dist=128):
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_dist = max_dist
        self.embedding = _Embedding(num_buckets, num_heads)
        self._bucket_cache = {}

    def _bucket_table(self, lq, lk):
        key = (lq, lk)
        cached = self._bucket_cache.get(key)
        if cached is not None:
            return cached
        rel_pos = np.arange(lk, dtype=np.int64)[None, :] - \
            np.arange(lq, dtype=np.int64)[:, None]
        if self.bidirectional:
            num_buckets = self.num_buckets // 2
            rel_buckets = (rel_pos > 0).astype(np.int64) * num_buckets
            rel_pos = np.abs(rel_pos)
        else:
            num_buckets = self.num_buckets
            rel_buckets = np.zeros_like(rel_pos)
            rel_pos = -np.minimum(rel_pos, 0)

        max_exact = num_buckets // 2
        rel_f = rel_pos.astype(np.float32)
        safe = np.maximum(rel_f, float(max_exact))
        rel_pos_large = max_exact + (
            np.log(safe / max_exact) / math.log(self.max_dist / max_exact)
            * (num_buckets - max_exact)).astype(np.int64)
        rel_pos_large = np.minimum(rel_pos_large, num_buckets - 1)
        rel_buckets = rel_buckets + np.where(rel_pos < max_exact, rel_pos,
                                             rel_pos_large)
        if len(self._bucket_cache) > 8:
            self._bucket_cache.clear()
        self._bucket_cache[key] = rel_buckets
        return rel_buckets

    def execute(self, lq, lk):
        table = self._bucket_table(lq, lk)
        embeds = self.embedding(jt.array(table))
        embeds = embeds.permute(2, 0, 1).unsqueeze(0)
        return embeds


class T5SelfAttention(jt.nn.Module):
    def __init__(self, dim, dim_attn, dim_ffn, num_heads, num_buckets,
                 shared_pos=True, dropout=0.1):
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.shared_pos = shared_pos

        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, dim_attn, num_heads, dropout)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, dim_ffn, dropout)
        self.pos_embedding = None if shared_pos else T5RelativeEmbedding(
            num_buckets, num_heads, bidirectional=True)

    def execute(self, x, mask=None, pos_bias=None):
        e = pos_bias if self.shared_pos else self.pos_embedding(
            x.shape[1], x.shape[1])
        x = x + self.attn(self.norm1(x), mask=mask, pos_bias=e)
        x = x + self.ffn(self.norm2(x))
        return x


class T5Encoder(jt.nn.Module):
    def __init__(self, vocab, dim, dim_attn, dim_ffn, num_heads, num_layers,
                 num_buckets, shared_pos=True, dropout=0.1):
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_buckets = num_buckets
        self.shared_pos = shared_pos

        self.token_embedding = _Embedding(vocab, dim)
        self.pos_embedding = T5RelativeEmbedding(
            num_buckets, num_heads, bidirectional=True) if shared_pos else None
        self.dropout = Dropout()
        self.blocks = jt.nn.Sequential(*[
            T5SelfAttention(dim, dim_attn, dim_ffn, num_heads, num_buckets,
                            shared_pos, dropout) for _ in range(num_layers)
        ])
        self.norm = T5LayerNorm(dim)

    def execute(self, ids, mask=None):
        x = self.token_embedding(ids)
        x = self.dropout(x)
        e = self.pos_embedding(x.shape[1], x.shape[1]) if self.shared_pos \
            else None
        for block in self.blocks:
            x = block(x, mask, pos_bias=e)
        x = self.norm(x)
        return self.dropout(x)


def umt5_xxl_encoder():
    return T5Encoder(
        vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240, num_heads=64,
        num_layers=24, num_buckets=32, shared_pos=False, dropout=0.1)


class HuggingfaceTokenizer:
    """Framework-agnostic tokenizer wrapper producing numpy int64 ids."""

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, 'whitespace', 'lower', 'canonicalize')
        self.name = name
        self.seq_len = seq_len
        self.clean = clean
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)

    def _clean(self, text):
        if self.clean in ('whitespace', 'lower', 'canonicalize'):
            text = whitespace_clean(basic_clean(text))
        if self.clean == 'lower':
            text = text.lower()
        return text

    def __call__(self, sequence, return_mask=False, **kwargs):
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(u) for u in sequence]
        _kwargs = dict(kwargs)
        if self.seq_len is not None:
            _kwargs.update({
                'padding': 'max_length',
                'truncation': True,
                'max_length': self.seq_len,
            })
        ids = self.tokenizer(sequence, **_kwargs)
        input_ids = np.array(ids['input_ids'], dtype=np.int64)
        if return_mask:
            return input_ids, np.array(ids['attention_mask'], dtype=np.int64)
        return input_ids


class T5EncoderModel:
    def __init__(self, model_max_length, checkpoint_path=None,
                 tokenizer_path=None):
        self.model_max_length = model_max_length
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path

        model = umt5_xxl_encoder()
        logging.info(f'loading {checkpoint_path}')
        if checkpoint_path.endswith('.npz'):
            weights = np.load(checkpoint_path)
            model.load_state_dict(dict(weights))
            weights.close()
        else:
            from .utils import load_state_dict_checked, load_torch_state_dict
            load_state_dict_checked(model, load_torch_state_dict(checkpoint_path))
        self.model = model
        self.tokenizer = HuggingfaceTokenizer(
            name=tokenizer_path, seq_len=model_max_length, clean='whitespace')
        self.output_dim = self.model.dim
        self.y_embedder = None

    @property
    def t5(self):
        return self

    def encode(self, texts):
        ids, mask = self.tokenizer(
            texts, return_mask=True, add_special_tokens=True)
        ids = jt.array(ids)
        mask = jt.array(mask)
        context = self.model(ids, mask)
        return dict(y=context[:, None], y_mask=mask)
