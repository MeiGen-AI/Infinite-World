#!/usr/bin/env python3
"""Infinite-World action-conditioned video generation, Jittor port.

Mirrors scripts/infworld_inference.py from the original PyTorch repository:

  condition image -> VAE latent -> N chunks of 81 frames (latent T=21)
  each chunk: flow-matching sampling (CFG 5.0, shift 7, reversed velocity)
  -> decode -> append frames -> encode growing buffer for the next chunk.
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import jittor as jt

from infworld_jt import (RFlowScheduler, T5EncoderModel, WanModel,
                         WanVAEModelWrapper)
from infworld_jt.utils import (ASPECT_RATIO_627_F64, get_action_slice,
                               load_action_sequence, load_condition_video,
                               load_state_dict_checked,
                               load_torch_state_dict, save_silent_video)

DEFAULT_CKPT_ROOT = '/dev/shm/infinite_world/checkpoints'
DEFAULT_PROJECT_ROOT = os.path.dirname(HERE)  # Infinite-World repo root

NEGATIVE_PROMPT = (
    "many cars, crowds, Vivid hues, overexposed, static, blurry details, "
    "subtitles, style, work, artwork, image, still, overall grayish, worst "
    "quality, low quality, JPEG compression artifacts, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn face, deformed, "
    "disfigured, deformed limbs, fused fingers, motionless image, cluttered "
    "background, three legs, crowded background, walking backwards.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',
                   default=os.path.join(DEFAULT_CKPT_ROOT,
                                        'infinite_world_model.ckpt'))
    p.add_argument('--vae-pth',
                   default=os.path.join(DEFAULT_CKPT_ROOT, 'models',
                                        'Wan2.1_VAE.pth'))
    p.add_argument('--t5-pth',
                   default=os.path.join(DEFAULT_CKPT_ROOT, 'models',
                                        'models_t5_umt5-xxl-enc-bf16.pth'))
    p.add_argument('--tokenizer-path',
                   default=os.path.join(DEFAULT_CKPT_ROOT, 'models', 'google',
                                        'umt5-xxl'))
    p.add_argument('--image',
                   default=os.path.join(DEFAULT_PROJECT_ROOT, 'assets',
                                        'example_case', '0001.jpg'))
    p.add_argument('--actions',
                   default=os.path.join(DEFAULT_PROJECT_ROOT, 'assets',
                                        'example_case', '0001.json'))
    p.add_argument(
        '--prompt',
        default='A serene campus walkway lined with modern glass buildings, '
                'green ivy climbing some walls, empty benches, soft dappled '
                'sunlight through maple trees.')
    p.add_argument('--negative-prompt', default=NEGATIVE_PROMPT)
    p.add_argument('--num-chunks', type=int, default=13)
    p.add_argument('--num-frames', type=int, default=81,
                   help='frames per chunk (actions slice length)')
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--shift', type=float, default=7.0)
    p.add_argument('--cfg', type=float, default=5.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--height', type=int, default=None,
                   help='force output height instead of bucket lookup')
    p.add_argument('--width', type=int, default=None,
                   help='force output width instead of bucket lookup')
    p.add_argument('--output', default=os.path.join(HERE, 'outputs',
                                                    'infworld_jt'))
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--high-quality', action='store_true',
                   help='lossless (crf 0, veryslow) x264 encode')
    return p.parse_args()


def build_models(args):
    print('[InfWorld] loading VAE ...')
    vae = WanVAEModelWrapper(vae_pth=args.vae_pth)

    print('[InfWorld] loading text encoder ...')
    text_encoder = T5EncoderModel(
        model_max_length=512,
        checkpoint_path=args.t5_pth,
        tokenizer_path=args.tokenizer_path)

    print('[InfWorld] loading DiT ...')
    dit = WanModel(
        patch_size=(1, 2, 2),
        model_max_length=512,
        in_channels=20,
        dim=1536,
        ffn_dim=8960,
        freq_dim=256,
        caption_channels=4096,
        out_channels=16,
        num_heads=12,
        num_layers=30)
    state = load_torch_state_dict(args.checkpoint)
    state.pop('pos_embed_temporal', None)
    state.pop('pos_embed', None)
    load_state_dict_checked(dit, state)
    del state
    jt.sync_all()
    return vae, text_encoder, dit


def main():
    args = parse_args()
    if not jt.has_cuda:
        raise SystemExit('CUDA is required; Jittor did not detect a GPU.')
    jt.flags.use_cuda = 1
    jt.set_global_seed(args.seed)

    t_start = time.time()
    vae, text_encoder, dit = build_models(args)
    print(f'[InfWorld] models ready in {time.time() - t_start:.1f}s')

    scheduler = RFlowScheduler(
        num_timesteps=1000,
        num_sampling_steps=args.steps,
        shift=args.shift,
        use_timestep_transform=True,
        use_reversed_velocity=True,
        cfg_scale=args.cfg)

    force_size = None
    if args.height is not None and args.width is not None:
        force_size = (args.height, args.width)
    cond_video, target_size = load_condition_video(
        args.image, ASPECT_RATIO_627_F64, force_size=force_size)
    move_indices, view_indices = load_action_sequence(args.actions)
    print(f'[InfWorld] condition image: {args.image}')
    print(f'[InfWorld] bucket size: {target_size[0]}x{target_size[1]}, '
          f'actions: {len(move_indices)}')

    with jt.no_grad():
        cond_latent = vae.encode(cond_video)
    latent_size = list(cond_latent.shape)
    latent_size[2] = 21
    print(f'[InfWorld] condition latent {tuple(cond_latent.shape)}, '
          f'z_size={latent_size}')

    video_buffer = cond_video
    for chunk_idx in range(args.num_chunks):
        chunk_t0 = time.time()
        curr_start = video_buffer.shape[2] - 1
        move, view = get_action_slice(move_indices, view_indices, curr_start,
                                      args.num_frames)
        additional_args = {
            'image_cond': cond_latent if chunk_idx == 0 else None,
            'move': jt.array(move[None]),
            'view': jt.array(view[None]),
        }
        with jt.no_grad():
            if chunk_idx > 0:
                additional_args['image_cond'] = vae.encode(video_buffer)
            samples = scheduler.sample(
                model=dit,
                text_encoder=text_encoder,
                z_size=latent_size,
                prompts=[args.prompt],
                guidance_scale=args.cfg,
                negative_prompts=[args.negative_prompt],
                additional_args=additional_args)
            decoded_chunk = vae.decode(samples)
            video_buffer = jt.concat(
                [video_buffer, decoded_chunk[:, :, 1:]], dim=2)
        jt.sync_all()
        print(f'[InfWorld] chunk {chunk_idx + 1}/{args.num_chunks} done in '
              f'{time.time() - chunk_t0:.1f}s, total frames: '
              f'{video_buffer.shape[2]}')
        jt.gc()

    save_silent_video(video_buffer, args.output, fps=args.fps,
                      high_quality=args.high_quality)
    print(f'[InfWorld] total time: {time.time() - t_start:.1f}s')


if __name__ == '__main__':
    main()