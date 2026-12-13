"""Small helpers for the Jittor Infinite-World inference port."""

import json
import math
import os

import cv2
import numpy as np
import jittor as jt

MOVE_ACTION_MAP = {
    'no-op': 0,
    'go forward': 1,
    'go back': 2,
    'go left': 3,
    'go right': 4,
    'go forward and go left': 5,
    'go forward and go right': 6,
    'go back and go left': 7,
    'go back and go right': 8,
    'uncertain': 9,
}

VIEW_ACTION_MAP = {
    'no-op': 0,
    'turn up': 1,
    'turn down': 2,
    'turn left': 3,
    'turn right': 4,
    'turn up and turn left': 5,
    'turn up and turn right': 6,
    'turn down and turn left': 7,
    'turn down and turn right': 8,
    'uncertain': 9,
}

ASPECT_RATIO_627_F64 = {
    '0.26': ([320, 1216], 1), '0.38': ([384, 1024], 1),
    '0.50': ([448, 896], 1), '0.67': ([512, 768], 1),
    '0.82': ([576, 704], 1), '1.00': ([640, 640], 1),
    '1.22': ([704, 576], 1), '1.50': ([768, 512], 1),
    '1.86': ([832, 448], 1), '2.00': ([896, 448], 1),
    '2.50': ([960, 384], 1), '2.83': ([1088, 384], 1),
    '3.60': ([1152, 320], 1), '3.80': ([1216, 320], 1),
    '4.00': ([1280, 320], 1),
}


def load_torch_state_dict(path):
    """Load a PyTorch checkpoint as a dict of fp32 numpy arrays."""
    import torch
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and isinstance(obj.get('state_dict'), dict):
        obj = obj['state_dict']
    out = {}
    for k, v in obj.items():
        if hasattr(v, 'float'):
            out[k] = v.detach().float().numpy()
    return out


def load_model_weights(model, path, drop_keys=()):
    state = load_torch_state_dict(path)
    for k in drop_keys:
        state.pop(k, None)
    model.load_state_dict(state)
    model_state = model.state_dict()
    return state, model_state


def load_state_dict_checked(model, state):
    """load_state_dict that fails loudly if the checkpoint misses parameters."""
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    if missing:
        raise RuntimeError(
            f'{len(missing)} parameters missing from checkpoint, e.g. '
            f'{missing[:8]}')
    if unexpected:
        print(f'[weights] {len(unexpected)} unused checkpoint keys, e.g. '
              f'{unexpected[:8]}')
    model.load_state_dict(state)


def _resize_center_crop(image, target_size):
    oh, ow = image.shape[:2]
    th, tw = target_size
    scale = max(th / oh, tw / ow)
    fh = math.ceil(scale * oh)
    fw = math.ceil(scale * ow)
    resized = cv2.resize(image, (fw, fh), interpolation=cv2.INTER_AREA)
    top = int(round((fh - th) / 2.0))
    left = int(round((fw - tw) / 2.0))
    return resized[top:top + th, left:left + tw]


def load_condition_video(image_path, bucket_config=ASPECT_RATIO_627_F64,
                         force_size=None):
    """Returns jt.Var [1, 3, 1, H, W] in [-1, 1]."""
    ext = os.path.splitext(image_path)[1].lower()
    if ext in ('.mp4', '.avi', '.mov', '.mkv', '.webm'):
        cap = cv2.VideoCapture(image_path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f'cannot read video {image_path}')
        frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)]
    else:
        image = cv2.imread(image_path)
        if image is None:
            raise RuntimeError(f'cannot read image {image_path}')
        frames = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB)]

    processed = []
    for frame in frames:
        if force_size is not None:
            target = tuple(force_size)
        else:
            ratio = frame.shape[0] / frame.shape[1]
            key = sorted(bucket_config.keys(),
                         key=lambda x: abs(float(x) - ratio))[0]
            target = tuple(bucket_config[key][0])
        crop = _resize_center_crop(frame, target)
        t = crop.astype(np.float32) / 255.0
        t = (t - 0.5) * 2.0
        processed.append(t.transpose(2, 0, 1)[None, :, None])
    video = np.concatenate(processed, axis=2)
    return jt.array(np.ascontiguousarray(video)), target


def load_action_sequence(action_path):
    with open(action_path, 'r') as f:
        actions = json.load(f)
    move = [MOVE_ACTION_MAP[a['move']] for a in actions]
    view = [VIEW_ACTION_MAP[a['view']] for a in actions]
    return move, view


def get_action_slice(move, view, start, num_frames=81):
    m = np.array(move[start:start + num_frames], dtype=np.int64)
    v = np.array(view[start:start + num_frames], dtype=np.int64)
    if m.shape[0] < num_frames:
        pad = num_frames - m.shape[0]
        m = np.concatenate([m, np.zeros(pad, dtype=np.int64)])
        v = np.concatenate([v, np.zeros(pad, dtype=np.int64)])
    return m, v


def save_silent_video(video, save_path, fps=30, high_quality=False):
    """video: jt.Var [B, C, T, H, W] in [-1, 1]."""
    import imageio
    video = video[0].numpy()
    frames = (video + 1.0) / 2.0
    frames = np.clip(frames * 255, 0, 255).astype(np.uint8)
    frames = frames.transpose(1, 2, 3, 0)
    if not save_path.endswith('.mp4'):
        save_path += '.mp4'
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    if high_quality:
        ffmpeg_params = ['-c:v', 'libx264', '-crf', '0', '-preset', 'veryslow']
    else:
        ffmpeg_params = ['-c:v', 'libx264', '-crf', '18', '-preset', 'medium']
    writer = imageio.get_writer(save_path, fps=fps, codec='libx264',
                                quality=9, ffmpeg_params=ffmpeg_params)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f'Saved: {save_path}')