"""Jittor port of the RFlow scheduler used by Infinite-World."""

import numpy as np
import jittor as jt


def timestep_transform(t, shift=5.0, num_timesteps=1000):
    t = t / np.float32(num_timesteps)
    new_t = np.float32(shift) * t / (np.float32(1) + (np.float32(shift) - 1) * t)
    return new_t * np.float32(num_timesteps)


class RFlowScheduler:
    def __init__(self, num_timesteps=1000, num_sampling_steps=10, shift=5.0,
                 use_timestep_transform=False, use_reversed_velocity=False,
                 cfg_scale=7.0, **kwargs):
        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        self.use_reversed_velocity = use_reversed_velocity
        self.cfg_scale = cfg_scale
        self.use_timestep_transform = use_timestep_transform
        self.shift = shift

    def sample(self, model, text_encoder, z_size, prompts, guidance_scale=None,
               negative_prompts=None, additional_args=None, z_init=None,
               progress=True):
        if guidance_scale is None:
            guidance_scale = self.cfg_scale

        z = jt.randn(z_size) if z_init is None else jt.array(
            np.asarray(z_init, dtype='float32'))

        prompts = list(prompts) + list(negative_prompts)
        model_args = text_encoder.encode(prompts)
        if additional_args is not None:
            model_args.update(additional_args)

        timesteps = list(np.linspace(self.num_timesteps, 1,
                                     self.num_sampling_steps,
                                     dtype=np.float32))
        if self.use_timestep_transform:
            timesteps = [timestep_transform(np.float32(t), shift=self.shift,
                                            num_timesteps=self.num_timesteps)
                         for t in timesteps]

        image_cond = model_args.pop('image_cond')
        model_args['image_cond'] = jt.concat([image_cond, image_cond], dim=0)

        n = z.shape[0]
        iterator = range(len(timesteps))
        if progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator)
            except ImportError:
                pass

        dt_scale = np.float32(1.0 / self.num_timesteps)
        for i in iterator:
            t = timesteps[i]
            t_batch = jt.array(np.full((2 * n,), t, dtype=np.float32))

            z_in = jt.concat([z, z], dim=0)
            pred = model(z_in, t_batch, **model_args)
            pred = pred[:, :, pred.shape[2] - z.shape[2]:]

            pred_cond, pred_uncond = jt.chunk(pred, 2, dim=0)
            v_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            if self.use_reversed_velocity:
                v_pred = -v_pred

            if i < len(timesteps) - 1:
                dt = np.float32(timesteps[i] - timesteps[i + 1])
            else:
                dt = np.float32(timesteps[i])
            z = z + v_pred * (dt * dt_scale)
        return z