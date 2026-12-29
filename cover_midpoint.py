"""Match MLX's float32 DiT noise using the Threefry2x32-20 counter algorithm.

Adapted from acemusic/backend/pytorch/dit_noise.py and dit_sampling.py,
ACE Music V1 Flash d1842dcfa8fc9a6fecbd65273777b2a19b66ee34.
Copyright ACE Music contributors. Apache-2.0. See LICENSE_ACE.txt.
Modified 2026-12-26 for Studio channel layout, cancellation and full-context sampling for Cover and Composer.

Reference: mlx v0.32.5, mlx/random.cpp (uniform and normal) and
mlx/backend/cpu/threefry.cpp. PyTorch supplies the inverse error function.
"""

import numpy as np
import torch


def seeded_noise(frames, seed):
    """Apply Threefry2x32 to MLX's split counter, then its uniform-to-normal transform."""
    # DiT latents have 128 channels, so the two counter halves are equally sized.
    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left += right
            right = left ^ ((right << shift) | (right >> (32 - shift)))
        left += np.uint32(keys[(block + 1) % 3])
        right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)

    # These rounded endpoints match mlx.random.normal with a float32 output.
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0**-32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    normal = torch.from_numpy(uniform).erfinv_().mul_(2**0.5)
    return normal.reshape(frames, 128)


def midpoint(count, seed, device, steps, flow, progress):
    """Flash Midpoint with two velocity evaluations per solver interval."""
    eps = seeded_noise(count, seed).T.contiguous().unsqueeze(0).to(device)
    x0 = torch.zeros_like(eps)
    times = torch.linspace(1., 0., steps + 1, device='cpu', dtype=torch.float32).tolist()
    for i, (start, end) in enumerate(zip(times, times[1:])):
        progress('DiT', 2 * i, 2 * steps)
        state = (1 - start) * x0 + start * eps
        first = flow(state, start)
        mid = (start + end) / 2
        progress('DiT', 2 * i + 1, 2 * steps)
        middle = flow((1 - mid) * (state - start * first) + mid * (state + (1 - start) * first), mid)
        x0, eps = state - start * middle, state + (1 - start) * middle
    progress('DiT', 2 * steps, 2 * steps)
    return x0
