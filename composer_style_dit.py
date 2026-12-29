"""Composer Style, adapted from ACE Music V1 Flash v0.4.3, Pipeline.render_whole.
Copyright ACE Music contributors. Apache-2.0, see LICENSE_ACE.txt.
Modified for the Studio [1,128,time] layout and shared full-context solver.
"""

import torch

from .edit_flow import render_window


def render_style(model, text, words, codes, style, steps, method, seed, device, dtype, progress):
    """Lock the mix and its trailing silence in front of the new song for every DiT step."""
    reference, tokens = style['latent'], style['tokens']
    if tokens is None or not len(tokens) or len(tokens) % 2 or reference.shape != (len(tokens), 128):
        raise ValueError('Référence Style endommagée. Prépare à nouveau cet extrait.')
    # The text towers have seen only the new song. The time marks, silence
    # padding and seeded noise span the *combined* sequence, in a single pass.
    sequence = list(tokens) + list(codes)
    ids = torch.tensor([sequence], device=device, dtype=torch.long)
    conditions = model.prepare(text, words, ids, len(sequence), streaming=False)
    combined = render_window(
        model, conditions, len(sequence), steps, method, seed, device, dtype, progress,
        reference=reference, tail=reference[:0], redo=0, streaming=False,
    )
    # Remove the entire prefix before the latent is saved or the WAV decoded.
    return combined[..., len(reference):].contiguous()
