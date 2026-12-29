"""Variation only, ACE Music V1 Flash v0.4.1 PyTorch DiT (SDPA).
Adapted 2026-12-27 from acemusic/backend/pytorch/{dit_tower,dit_model}.py
(Copyright ACE Music contributors), and Hugging Face Transformers v5.20.0
models/qwen3_5/modeling_qwen3_5.py, Copyright 2025 The Qwen Team and
The HuggingFace Inc. team. Apache-2.0, see LICENSE_ACE.txt.
Uses the Studio checkpoint layout and per-instance projections. Full sequences
only, no LM cache, no changes to the common Qwen or decoder implementations.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .dit import AceMusicFlashDiT
from .layers import Qwen35Transformer


def _rms(x, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _norm(module, x):
    return (_rms(x, module.eps) * (1.0 + module.weight.float())).to(x.dtype)


def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _delta(query, key, value, decay, beta, chunk_size=64):
    """Transformers torch_chunk_gated_delta_rule for the non-cached DiT."""
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)  # -1 is the padded sequence length
    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    # Pad sequence length to be a multiple of chunk_size. Padding is described as (left_pad, right_pad) for each dim.
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    # Apply beta to K and V, which is the "learning rate" of the recurrent state for a given token, ie. how much the new
    # state influence the old state. Beta is often normalized to (0, 1) where 0 = no update; 1 = overwrite old state.
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # Reshape all tensors to chunk the sequence dimension (adds a new dimension of size chunk_size)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    # Create a chunk-sized strictly upper triangular mask, ie. the mask of what a causal chunk may not attend to
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)

    # Cumulative decay within each chunk (dim 3 is the position inside the chunk). Since decay is in log space,
    # cum_decay[..., t] is the log of a product of decays between the start of the chunk and position t
    cum_decay = decay.cumsum(dim=3)

    # First phase: compute intra-chunk quantities.
    # The pairwise decays: pairwise_decay[..., i, j] = exp(cum_decay_i - cum_decay_j) is the decay accumulated between
    # positions j and i of a chunk. Positive values are masked to -inf before exp to avoid overflow
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()  # with the exp, we exit log space, so we can apply this decay to the states

    # Compute auxiliary tensors: the Upper Triangular (ut) transform system and the intra-chunk attn (QK dot product)
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    core_attn_out = torch.zeros_like(new_values)

    # Apply decay once rather than in each chunk
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Second phase: the sequential scan over chunks
    for i in range(num_chunks):
        # Compute attention output for the current chunk: add the read of the previous recurrent state
        # (inter_chunk_attn) with the within-chunk attention (intra_chunk_attn)
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        # Update the recurrent state: new recurrent state (S_t+1) = decayed old state (S_t * (I-βkk^T)) + update (βvk^T)
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out


def _gdn(mixer, hidden, refiner):
    batch, length, _ = hidden.shape
    width = mixer.key_dim
    shape = (batch, length, mixer.num_key_heads, mixer.key_head_dim)
    projected = mixer.in_proj_qkv(hidden).transpose(1, 2)
    gate = mixer.in_proj_z(hidden)
    b = mixer.in_proj_b(hidden)
    a = mixer.in_proj_a(hidden)
    conv = mixer.conv1d
    mixed = F.silu(conv(projected)[..., :length]).transpose(1, 2)
    q, k, v = mixed.split((width, width, mixer.value_dim), dim=-1)
    q, k = q.reshape(shape), k.reshape(shape)
    v = v.reshape(batch, length, mixer.num_value_heads, mixer.value_head_dim)
    decay = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
    state = _delta(q, k, v, decay, b.sigmoid()).reshape(-1, mixer.value_head_dim)
    gated = mixer.norm.weight * _rms(state, mixer.norm.eps).to(state.dtype)
    gated = (gated * F.silu(gate.reshape_as(state).float())).to(state.dtype)
    output = mixer.out_proj(gated.reshape(batch, length, -1))
    # ACE reads the post-convolution query, before the recurrence normalizes it.
    # Wrapped projections (ConvRot/LoRA) already supplied the adapted query.
    if refiner and type(mixer.in_proj_qkv) is nn.Linear:
        raw = F.linear(hidden, mixer.in_proj_qkv.weight[:width]).transpose(1, 2)
        q = F.conv1d(raw, conv.weight[:width], padding=conv.padding, groups=width)
        q = F.silu(q[..., :length]).transpose(1, 2).reshape(shape)
    return output, q


def _positions(length, device, dtype):
    # All three Qwen axes carry the same position in a single song.
    idx = torch.arange(0, 64, 2, dtype=torch.float32, device=device)
    inv = 1.0 / (10000000.0 ** (idx / 64))
    angle = torch.arange(length, device=device).float()[:, None] * inv
    return tuple(torch.cat((v, v), -1).to(dtype)[None, None]
                 for v in (angle.cos(), angle.sin()))


def _rotate(x, positions):
    cos, sin = positions
    d = cos.shape[-1]
    part = x[..., :d]
    left, right = part.chunk(2, dim=-1)
    rotated = part * cos + torch.cat((-right, left), dim=-1) * sin
    return torch.cat((rotated, x[..., d:]), dim=-1)


def _attention(mixer, hidden, positions, causal):
    batch, length, _ = hidden.shape
    dim = mixer.head_dim
    shape = (batch, length, -1, dim)
    q, gate = mixer.q_proj(hidden).view(batch, length, -1, 2 * dim).chunk(2, -1)
    q = _rotate(_norm(mixer.q_norm, q).transpose(1, 2), positions)
    k = _rotate(_norm(mixer.k_norm, mixer.k_proj(hidden).view(shape)).transpose(1, 2), positions)
    v = mixer.v_proj(hidden).view(shape).transpose(1, 2)
    out = F.scaled_dot_product_attention(
        q, k, v, is_causal=causal and length > 1, scale=dim ** -0.5,
        enable_gqa=mixer.num_heads != mixer.num_kv_heads,
    )
    out = out.transpose(1, 2).contiguous().view(batch, length, -1)
    return mixer.o_proj(out * gate.reshape_as(out).sigmoid()), q.transpose(1, 2)


def _refine(layer, mixed, query, start):
    heads, width = query.shape[-2:]

    def bank(weight):
        rows = weight.unflatten(-1, (heads, width)).transpose(0, 1)
        return rows.unsqueeze(0).expand(query.shape[0], -1, -1, -1).contiguous()

    update = F.scaled_dot_product_attention(
        query[:, start:].transpose(1, 2).contiguous(),
        bank(layer.refiner_key), bank(layer.refiner_value),
    ).transpose(1, 2).flatten(2)
    audio = mixed[:, start:] + (layer.refiner_scale * update).to(mixed.dtype)
    return torch.cat((mixed[:, :start], audio), dim=1)


def _layer(layer, hidden, positions, reverse, audio_start):
    refiner = hasattr(layer, "refiner_key")
    if reverse is not None and not refiner:
        hidden = hidden[:, reverse]
    x = _norm(layer.input_layernorm, hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention(layer.self_attn, x, positions, audio_start is None)
    else:
        if reverse is not None and refiner:
            x = x[:, reverse]
        mixed, query = _gdn(layer.linear_attn, x, refiner)
        if reverse is not None and refiner:
            mixed, query = mixed[:, reverse], query[:, reverse]
    if refiner:
        mixed = _refine(layer, mixed, query, audio_start)
    residual = hidden + mixed
    mlp = layer.mlp
    x = _norm(layer.post_attention_layernorm, residual)
    result = residual + mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    return result[:, reverse] if reverse is not None and not refiner else result


class VariationTextTower(Qwen35Transformer):
    """Only the two causal conditioning towers inside the Variation DiT."""
    def forward(self, ids, dtype):
        hidden = self.embed_tokens(ids, out_dtype=dtype)
        positions = _positions(hidden.shape[1], hidden.device, dtype)
        for layer in self.layers:
            hidden = _layer(layer, hidden, positions, None, None)
        return _norm(self.norm, hidden)


class VariationDiT(AceMusicFlashDiT):
    def prepare(self, prompt, lyrics, codes, frames, *, streaming=False):
        context, fixed, music = super().prepare(prompt, lyrics, codes, frames, streaming=streaming)
        length = context.shape[1] + 1 + fixed.shape[1]
        positions = _positions(length, context.device, context.dtype)
        reverse = torch.arange(length - 1, -1, -1, device=context.device)
        # ACE computes the time frequencies on CPU before transfer.
        freq = torch.exp(-torch.log(torch.tensor(10000, device="cpu")) *
                         torch.arange(128, dtype=torch.float32, device="cpu") / 128)
        return context, fixed, music, positions, reverse, freq.to(context.device)

    def forward(self, x, timestep, context, fixed, music, positions, reverse, freq):
        # FlowText2Music projects one contiguous [frames, 128] matrix per call.
        # A strided 3-D input can select a different BF16 bias/add kernel.
        audio = x.squeeze(0).T.contiguous()
        if audio.shape[0] < fixed.shape[1]:
            tail = self.silence_latents[0, audio.shape[0] % self.silence_latents.shape[1]]
            audio = torch.cat((audio, tail.to(audio)[None]), dim=0)
        audio = self.proj_in(torch.cat((self.target_proj(audio), fixed[0]), dim=-1)) + music[0]
        args = timestep.reshape(-1, 1).float() * freq[None]
        time = self.t_embed.mlp(torch.cat((args.cos(), args.sin()), -1).to(x.dtype))
        h = torch.cat((context, time[:, None], audio[None]), dim=1)
        start = context.shape[1] + 1
        for index, layer in enumerate(self.layers):
            direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
            h = _layer(layer, h, positions, direction, start)
        h = _norm(self.final_norm, h)[0, start:start + x.shape[-1]]
        return self.flow_head(self.proj_out(h)).T[None]
