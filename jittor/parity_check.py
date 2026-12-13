#!/usr/bin/env python3
"""Numerical parity check: Jittor port vs the PyTorch reference.

Runs the VAE (encode/decode) and the DiT (one forward) with identical weights
and inputs in both frameworks, then reports the max/mean absolute difference.

The reference DiT needs flash-attn; it is not installed here, so a small stub
backed by torch SDPA is injected (the reference itself only uses bf16 flash
attention, so exact agreement is not expected - we look for ~1e-3).

Usage:
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
        python parity_check.py [--skip-vae] [--skip-dit]
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CKPT_ROOT = '/dev/shm/infinite_world/checkpoints'
REF_ROOT = os.path.dirname(HERE)  # Infinite-World repo root (PyTorch reference)


def install_flash_attn_stub():
    import torch
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass

    import types
    mod = types.ModuleType('flash_attn')

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k,
                               max_seqlen_q=None, max_seqlen_k=None,
                               dropout_p=0.0, softmax_scale=None,
                               causal=False, window_size=(-1, -1),
                               deterministic=False, **kwargs):
        outs = []
        qs = cu_seqlens_q.long().tolist()
        ks = cu_seqlens_k.long().tolist()
        for i in range(len(qs) - 1):
            qi = q[qs[i]:qs[i + 1]].transpose(0, 1).unsqueeze(0)
            ki = k[ks[i]:ks[i + 1]].transpose(0, 1).unsqueeze(0)
            vi = v[ks[i]:ks[i + 1]].transpose(0, 1).unsqueeze(0)
            oi = torch.nn.functional.scaled_dot_product_attention(
                qi, ki, vi, dropout_p=dropout_p, scale=softmax_scale,
                is_causal=causal)
            outs.append(oi.squeeze(0).transpose(0, 1))
        return torch.cat(outs, 0)

    mod.flash_attn_varlen_func = flash_attn_varlen_func
    sys.modules['flash_attn'] = mod
    print('[parity] injected torch-SDPA flash_attn stub')


def report(name, ref, ours, atol, rtol=5e-3):
    import numpy as np
    ref = np.asarray(ref, dtype='float64')
    ours = np.asarray(ours, dtype='float64')
    assert ref.shape == ours.shape, f'{name}: shape {ref.shape} vs {ours.shape}'
    diff = np.abs(ref - ours)
    denom = np.sqrt((ref ** 2).sum() * (ours ** 2).sum())
    cosine = float((ref * ours).sum() / denom) if denom > 0 else 1.0
    absmax = float(np.abs(ref).max())
    rel = float(diff.max()) / max(absmax, 1e-6)
    ok = diff.max() <= atol + rtol * absmax and cosine > 0.999
    print(f'[parity] {name}: max {diff.max():.3e} mean {diff.mean():.3e} '
          f'rel {rel:.3e} absmax {absmax:.3f} cos {cosine:.6f} '
          f'{"OK" if ok else "FAIL"}')
    return ok


def seed_numpy():
    import numpy as np
    np.random.seed(0)


def check_vae(vae_pth, device):
    import numpy as np
    import torch
    import jittor as jt
    from infworld.vae import WanVAE as RefVAE
    from infworld_jt.vae import WanVAE as JtVAE

    print('[parity] loading VAE in both frameworks ...')
    ref = RefVAE(vae_pth=vae_pth, dtype=torch.float, device=device)
    ours = JtVAE(vae_pth=vae_pth)
    ok = True

    seed_numpy()
    x = (np.random.randn(1, 3, 5, 64, 64) * 0.5).astype('float32')
    with torch.no_grad():
        ref_mu = ref.model.encode(torch.from_numpy(x).to(device), ref.scale)
    with jt.no_grad():
        our_mu = ours.model.encode(jt.array(x), ours.scale)
    ok &= report('vae.encode', ref_mu.float().cpu().numpy(),
                 our_mu.numpy(), 2e-3)

    seed_numpy()
    z = np.random.randn(*our_mu.shape).astype('float32')
    with torch.no_grad():
        ref_out = ref.model.decode(torch.from_numpy(z).to(device), ref.scale)
    with jt.no_grad():
        our_out = ours.model.decode(jt.array(z), ours.scale)
    ok &= report('vae.decode', ref_out.float().clamp(-1, 1).cpu().numpy(),
                 jt.clamp(our_out, -1, 1).numpy(), 2e-3)

    del ref, ours
    torch.cuda.empty_cache()
    jt.gc()
    return ok


def check_dit(checkpoint, device):
    import numpy as np
    import torch
    import jittor as jt
    from infworld.models.dit_model import WanModel as RefWanModel
    from infworld_jt.dit import WanModel as JtWanModel
    from infworld_jt.utils import (load_state_dict_checked,
                                   load_torch_state_dict)

    cfg = dict(model_type='t2v', patch_size=(1, 2, 2), model_max_length=512,
               in_channels=20, dim=1536, ffn_dim=8960, freq_dim=256,
               caption_channels=4096, out_channels=16, num_heads=12,
               num_layers=30, use_convenc=True)
    print('[parity] loading DiT reference (fp32, SDPA stub attention) ...')
    ref = RefWanModel(**cfg).float()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'state_dict' in state:
        state = state['state_dict']
    state.pop('pos_embed_temporal', None)
    state.pop('pos_embed', None)
    ref.load_state_dict(state, strict=False)
    ref = ref.to(device).eval()

    print('[parity] loading DiT Jittor ...')
    ours = JtWanModel(patch_size=(1, 2, 2), model_max_length=512,
                      in_channels=20, dim=1536, ffn_dim=8960, freq_dim=256,
                      caption_channels=4096, out_channels=16, num_heads=12,
                      num_layers=30)
    jt_state = load_torch_state_dict(checkpoint)
    jt_state.pop('pos_embed_temporal', None)
    jt_state.pop('pos_embed', None)
    load_state_dict_checked(ours, jt_state)
    del jt_state, state
    jt.sync_all()

    seed_numpy()
    x = (np.random.randn(2, 16, 21, 8, 8) * 0.5).astype('float32')
    cond = (np.random.randn(2, 16, 2, 8, 8) * 0.5).astype('float32')
    y = (np.random.randn(2, 1, 512, 4096) * 0.02).astype('float32')
    y_mask = np.zeros((2, 512), dtype=bool)
    y_mask[:, :8] = True
    move = np.random.randint(0, 10, (1, 81)).astype('int64')
    view = np.random.randint(0, 10, (1, 81)).astype('int64')
    t = np.array([500.0, 200.0], dtype='float32')

    with torch.no_grad():
        ref_out = ref(x=torch.from_numpy(x).to(device),
                      t=torch.from_numpy(t).to(device),
                      y=torch.from_numpy(y).to(device),
                      y_mask=torch.from_numpy(y_mask).to(device),
                      image_cond=torch.from_numpy(cond).to(device),
                      move=torch.from_numpy(move).to(device),
                      view=torch.from_numpy(view).to(device))
    with jt.no_grad():
        our_out = ours(jt.array(x), jt.array(t), jt.array(y),
                       jt.array(y_mask), image_cond=jt.array(cond),
                       move=jt.array(move), view=jt.array(view))
    ok = report('dit.forward', ref_out.float().cpu().numpy(),
                our_out.numpy(), 2e-2)

    # Long condition (>80 latent frames) exercises the sliding-window
    # re-encode in _encode_condition; use a small latent size to keep it fast.
    cond_long = (np.random.randn(2, 16, 81, 16, 16) * 0.5).astype('float32')
    x_small = (np.random.randn(2, 16, 21, 16, 16) * 0.5).astype('float32')
    with torch.no_grad():
        ref_long = ref(x=torch.from_numpy(x_small).to(device),
                       t=torch.from_numpy(t).to(device),
                       y=torch.from_numpy(y).to(device),
                       y_mask=torch.from_numpy(y_mask).to(device),
                       image_cond=torch.from_numpy(cond_long).to(device),
                       move=torch.from_numpy(move).to(device),
                       view=torch.from_numpy(view).to(device))
    with jt.no_grad():
        our_long = ours(jt.array(x_small), jt.array(t), jt.array(y),
                        jt.array(y_mask), image_cond=jt.array(cond_long),
                        move=jt.array(move), view=jt.array(view))
    ok &= report('dit.forward_long', ref_long.float().cpu().numpy(),
                 our_long.numpy(), 2e-2)

    del ref, ours
    torch.cuda.empty_cache()
    jt.gc()
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference-root', default=REF_ROOT)
    p.add_argument('--checkpoint',
                   default=os.path.join(CKPT_ROOT, 'infinite_world_model.ckpt'))
    p.add_argument('--vae-pth',
                   default=os.path.join(CKPT_ROOT, 'models',
                                        'Wan2.1_VAE.pth'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--skip-vae', action='store_true')
    p.add_argument('--skip-dit', action='store_true')
    args = p.parse_args()

    install_flash_attn_stub()
    sys.path.insert(0, os.path.abspath(args.reference_root))

    import jittor as jt
    jt.flags.use_cuda = 1

    ok = True
    if not args.skip_vae:
        ok &= check_vae(args.vae_pth, args.device)
    if not args.skip_dit:
        ok &= check_dit(args.checkpoint, args.device)

    print('[parity]', 'ALL OK' if ok else 'FAILURES')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()