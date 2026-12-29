# Adapted from ACE Music V1 Flash v0.4.1 (abb4b7d), ACE Music contributors.
# Apache-2.0, see LICENSE_ACE.txt. Modified 2026-12-26 for Studio DEV26.
"""Flow-ODE sampling for the DiT.

``steps`` counts network forwards here. The caller converts solver intervals
to that budget. All solvers operate on the ``(x0, eps)`` state pair.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

FLOW_SAMPLERS = ("euler", "ab3", "midpoint")


def euler_times(steps: int, shift: float) -> Tensor:
    """Euler node times fp32 [steps + 1] from t = 1 down to t = 0.

    ``u = linspace(1, 0, steps + 1)``; ``t = shift * u / (1 + (shift - 1) * u)``.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * u / (1 + (shift - 1) * u)).to(torch.float32)


def euler_sample(
    predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, times: Tensor, base: Tensor | None = None
) -> Tensor:
    """Integrate the flow ODE from ``times[0]`` (= 1 without ``base``) to ``times[-1]`` (= 0).

    The state is the pair ``(x0, eps)`` whose model input is
    ``(1 - t) * x0 + t * eps``; ``predict`` returns the velocity. ``noise`` is
    fp32 ``[S, D]`` and is the state at ``times[0]``. ``predict`` is called once
    per interval, ``len(times) - 1`` times. Returns the state at the last time,
    ``[S, D]``; it does not modify ``noise``.
    """
    x0 = torch.zeros_like(noise) if base is None else base
    eps = noise
    for index in range(len(times) - 1):
        time = float(times[index])
        velocity = predict(x0, eps, time)
        state = (1 - time) * x0 + time * eps
        x0 = state - time * velocity
        eps = state + (1 - time) * velocity
    return x0


def adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Weights ``w_j`` of the polynomial extrapolation over ``[end, start]``.

    ``(start - end) * sum_j w_j f_j`` integrates the polynomial through
    ``(nodes_j, f_j)``; ``nodes`` are newest first. Two-point Gauss-Legendre
    quadrature of the Lagrange basis, exact for the at most quadratic bases
    used here. Equal spacing gives ``1``; ``3/2, -1/2``; ``23/12, -16/12, 5/12``.
    """

    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2 for index in range(len(nodes))]


def _check_flow_sampler(sampler: str, steps: int) -> None:
    """Reject an unknown sampler or fewer steps than the method needs."""
    if sampler not in FLOW_SAMPLERS:
        raise ValueError(f"unknown flow sampler {sampler!r}, expected one of {FLOW_SAMPLERS}")
    if sampler == "ab3" and steps < 2:
        raise ValueError(f"the {sampler} sampler needs steps >= 2, got {steps}")


def ab3_sample(
    predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, times: Tensor, base: Tensor | None = None
) -> Tensor:
    """Integrate the flow ODE from ``times[0]`` to ``times[-1]`` with AB3.

    Third-order Adams-Bashforth with an explicit-midpoint start, on the grid
    ``times`` (``euler_times(steps - 1, shift)``: ``len(times) - 1`` intervals,
    2 forwards in the first and 1 in each later one). Step 0 takes one midpoint
    step to seed the history, step 1 is AB2, later steps are AB3 with the
    variable-step weights of :func:`adams_bashforth_weights`. The state is the
    ``(x0, eps)`` pair of :func:`euler_sample`, kept in float32; velocities are
    cast to float32 before use and the weighted sum is formed there too. The
    product rounds its state to the model dtype once per step; this keeps
    float32. Returns the state at ``times[-1]``, ``[S, D]``.
    """

    if len(times) < 2:
        raise ValueError("the ab3 sampler needs at least two grid nodes")
    x0 = torch.zeros_like(noise) if base is None else base
    eps = noise
    history: list[tuple[float, Tensor]] = []
    for index in range(len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1 - time) * x0 + time * eps
        velocity = predict(x0, eps, time).to(torch.float32)
        history = [(time, velocity), *history[:2]]
        if index == 0:
            # The midpoint pair evaluates to ``state - (step / 2) * velocity``.
            half = (state - time * velocity, state + (1 - time) * velocity)
            increment = predict(*half, time - step / 2).to(torch.float32)
        else:
            weights = adams_bashforth_weights([node for node, _ in history], time, time - step)
            increment = sum(weight * value for weight, (_, value) in zip(weights, history, strict=True))
        x0 = state - time * increment
        eps = state + (1 - time) * increment
    return x0


def flow_sample(
    sampler: str,
    predict: Callable[[Tensor, Tensor, float], Tensor],
    noise: Tensor,
    steps: int,
    shift: float,
    base: Tensor | None = None,
    strength: float = 1.0,
) -> Tensor:
    """Sample one chunk's flow ODE with exactly ``steps`` network forwards.

    ``sampler`` is one of :data:`FLOW_SAMPLERS`; ``predict`` is called once per
    network forward, in order of decreasing time.
    ``noise`` is fp32 ``[S, D]`` and is the state at t = 1. Returns the state at
    t = 0, ``[S, D]``; it does not modify ``noise``.

    With ``base``, a clean latent ``[S, D]``, the state starts at t = ``strength`` as
    ``(1 - strength) * base + strength * noise`` and the grid covers ``strength`` down to 0.
    """

    _check_flow_sampler(sampler, steps)
    if sampler == "midpoint":
        if steps % 2:
            raise ValueError("midpoint requires an even number of forward passes")
        times = (strength * euler_times(steps // 2, shift)).tolist()
        x0, eps = torch.zeros_like(noise) if base is None else base, noise
        for start, end in zip(times, times[1:]):
            state = (1 - start) * x0 + start * eps
            first = predict(x0, eps, start).float()
            # Reconstruct the half step from the same state pair as AB3 startup.
            middle = predict(state - start * first, state + (1 - start) * first, (start + end) / 2).float()
            x0, eps = state - start * middle, state + (1 - start) * middle
        return x0
    if sampler == "euler":
        return euler_sample(predict, noise, strength * euler_times(steps, shift), base)
    return ab3_sample(predict, noise, strength * euler_times(steps - 1, shift), base)


def render_window(model, conditions, count, steps, method, seed, device, dtype, progress, *,
                  reference, tail, redo=0, tail_redo=0, base=None, strength=1.0, streaming=False):
    """Adapt v0.4.1 PyTorch DiT.generate to the node's [1,128,time] layout.

    The Studio DiT itself pads odd windows with the checkpoint's silence row.
    """
    from .cover_midpoint import seeded_noise
    left = torch.as_tensor(reference, device=device, dtype=torch.float32)
    right = torch.as_tensor(tail, device=device, dtype=torch.float32)
    locked, after = len(left)-redo, count-len(right)+tail_redo
    if not (0 <= locked < after <= count and len(left)+len(right) <= count):
        raise ValueError('Contexte de raccord invalide.')
    if base is not None:
        base = torch.as_tensor(base, device=device, dtype=torch.float32)
        if base.shape != (count,128) or not 0 < strength <= 1:
            raise ValueError('Latent de variation invalide.')
    noise = seeded_noise(768 if streaming else count, seed).to(device)[:count]
    calls = steps * 2 if method == 'midpoint' else steps + int(method == 'ab3')
    done = 0

    def velocity(clean, eps, time):
        nonlocal done
        progress('DiT', done, calls)
        done += 1
        state = (1-time)*clean + time*eps
        if locked:
            state[:locked] = (1-time)*left[:locked] + time*noise[:locked]
        if after < count:
            state[after:] = (1-time)*right[tail_redo:] + time*noise[after:]
        x = state.T.contiguous().unsqueeze(0).to(dtype)
        return model(x,torch.tensor([time],device=device),*conditions)[0].T.float()

    out = flow_sample(method, velocity, noise, calls, 1., base, strength)
    out[:locked] = left[:locked]
    if redo:
        out[locked:len(left)] = torch.lerp(left[locked:],out[locked:len(left)],torch.linspace(0,1,redo,device=device)[:,None])
    if len(right):
        out[after:] = right[tail_redo:]
    if tail_redo:
        start = count-len(right)
        out[start:after] = torch.lerp(right[:tail_redo],out[start:after],torch.linspace(1,0,tail_redo,device=device)[:,None])
    progress('DiT', calls, calls)
    return out.T.contiguous().unsqueeze(0)
