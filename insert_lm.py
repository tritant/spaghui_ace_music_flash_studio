"""Insertion-only reference Qwen3.5 LM, ACE Music Flash 0.4.2.

Qwen3.5 fallback math from Hugging Face Transformers v5.20.0
(src/transformers/models/qwen3_5/modeling_qwen3_5.py).
Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
Loop boundary and generation recipe adapted from ACE Music contributors,
Apache-2.0 (LICENSE_ACE.txt). Native Studio checkpoint/LoRA layout and cache
storage are retained. The other modes never instantiate this subclass.
"""
import json
import math
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from studio_log import log
from .language import FlashLM, MUSIC_START, VOCAB, STOPS, SAMPLING_DEFAULTS, _insert_probabilities

ACT2FN = {"silu": F.silu}


def is_torchdynamo_exporting():
    # The reference Insert LM runs eagerly, not inside a CUDA graph or export.
    return False


def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes the gated delta rule, by chunking along the sequence dimension.
    Args:
        query: Query tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        key: Key tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        value: Value tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]. num_v_heads can be equal
            to num_k_heads, same for v_head_dim and k_head_dim.
        g: Decay (in log space) tensor of shape [batch_size, sequence_length, num_v_heads]: the recurrent state is
            multiplied by exp(g) at each step, so entries must be <= 0.
        beta: Beta tensor of shape [batch_size, sequence_length, num_v_heads]
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The recurrent state, an optional tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
        output_final_state: Whether to output the new recurrent state along with the output.
        use_qk_l2norm_in_kernel: If this flag is set to True, query and key vectors are L2-normalized.
    Returns:
        - The output tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]
        - Either None or the new recurrent state tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
    """
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)  # -1 is the padded sequence length
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (in fp32 to match the FLA library)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    # And always normalize queries by the head dimension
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

    # Gated delta attention uses a UT transform to condense several delta rule updates into a few matmuls. After the UT
    # system is solved, we can then compute the new_values (called "u" in the DeltaNet paper) and the decayed keys
    # reading the old state (k_cumdecay). In the update, the part of new_values that the old state already predicts is
    # subtracted out, so that only the correction is written to the recurrent state: this is the delta rule.

    # Not all export targets support the fast triangular solver, so we build the inverse by forward substitution then
    if not is_torchdynamo_exporting():
        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    else:
        ut_system = -ut_system.tril(-1)  # ut_system is masked to only keep the strictly lower triangle
        for i in range(1, chunk_size):
            row = ut_system[..., i, :i].clone()
            sub = ut_system[..., :i, :i].clone()
            ut_system[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        ut_system = ut_system + torch.eye(chunk_size, dtype=ut_system.dtype, device=ut_system.device)
        new_values, k_cumdecay = ut_system @ v_beta, ut_system @ decayed_k_beta

    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)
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

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Reshape the output to the orignal shape: flatten the chunk dimension, then drop padding
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes linear attention using the gated delta rule, by iterating over each token in the sequence dimension.
    Same args and return value as torch_chunk_gated_delta_rule, except for `chunk_size` because the sequence dim is not
    chunked."""
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (done once in fp32 for better accuracy)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # And always normalize queries by the head dimension
    query = query / (query.shape[-1] ** 0.5)

    # Create the storage for the last recurrent state, which will be updated in place. If a previous state is provided,
    # it is the starting point, otherwise start with a zeroed buffer.
    if initial_state is None:
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=value.dtype, device=value.device)
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)

    # Loop over each token and update the recurrent state
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        # Decay the recurrent state
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        # Update the recurrent state with the current token
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        # And use it to compute the attention output for the current token
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Removes the interleaving of cos and sin from GLM

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


def rms_norm(module, x):
    result = x.float()
    result = result * torch.rsqrt(result.pow(2).mean(-1, keepdim=True) + module.eps)
    return (result * (1.0 + module.weight.float())).to(x.dtype)


def gated_norm(module, x, gate):
    result = x.float()
    result = result * torch.rsqrt(result.pow(2).mean(-1, keepdim=True) + module.eps)
    result = module.weight * result.to(x.dtype)
    return (result * F.silu(gate.float())).to(x.dtype)


def inverse_frequencies(config, device):
    dim = int(config.head_dim * config.partial_rotary_factor)
    # HF initializes the non-persistent rotary buffer on CPU and moves it.
    return (1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float, device='cpu') / dim))).to(device)


def positions(inv, x, start):
    # All three multimodal position axes are identical for this text model.
    pos = torch.arange(start, start + x.shape[1], device=x.device).float()
    freq = pos[None, :, None] * inv[None, None, :]
    return tuple(torch.cat((v, v), dim=-1).to(x.dtype).expand(x.shape[0], -1, -1)
                 for v in (freq.cos(), freq.sin()))


def delta_net(mixer, hidden, cache):
    batch, length, _ = hidden.shape
    mixed = mixer.in_proj_qkv(hidden).transpose(1, 2)
    gate = mixer.in_proj_z(hidden).reshape(batch, length, -1, mixer.value_head_dim)
    b = mixer.in_proj_b(hidden)
    a = mixer.in_proj_a(hidden)
    conv = mixer.conv1d
    precomputed = "conv" in cache
    if precomputed and length == 1:
        mixed = causal_conv1d_update(mixed, cache["conv"], conv.weight.squeeze(1), conv.bias, "silu")
    else:
        if precomputed:
            # Supports a cached continuation of several tokens as in HF.
            mixed = torch.cat((cache["conv"][..., 1:], mixed), dim=-1)
        cache["conv"] = F.pad(mixed, (max(0, mixer.conv_kernel_size - mixed.shape[-1]), 0))[..., -mixer.conv_kernel_size:].contiguous()
        mixed = causal_conv1d_fn(mixed, conv.weight.squeeze(1), conv.bias, "silu")[..., -length:]
    q, k, v = mixed.transpose(1, 2).split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
    q = q.reshape(batch, length, -1, mixer.key_head_dim)
    k = k.reshape(batch, length, -1, mixer.key_head_dim)
    v = v.reshape(batch, length, -1, mixer.value_head_dim)
    beta = b.sigmoid()
    # The combined Studio checkpoint loader preserves these two tensors in
    # FP32; the official LM loads *all* weights to model dtype before computing g.
    g = -mixer.A_log.to(hidden.dtype).float().exp() * F.softplus(a.float() + mixer.dt_bias.to(hidden.dtype))
    groups = mixer.num_value_heads // mixer.num_key_heads
    if groups > 1:
        q, k = q.repeat_interleave(groups, dim=2), k.repeat_interleave(groups, dim=2)
    rule = torch_recurrent_gated_delta_rule if precomputed and length == 1 else torch_chunk_gated_delta_rule
    out, cache["state"] = rule(q, k, v, g=g, beta=beta, initial_state=cache.get("state"),
                               output_final_state=True, use_qk_l2norm_in_kernel=True)
    out = gated_norm(mixer.norm, out.reshape(-1, mixer.value_head_dim), gate.reshape(-1, mixer.value_head_dim))
    return mixer.out_proj(out.reshape(batch, length, -1))


def full_attention(mixer, hidden, position_embeddings, cache):
    batch, length, _ = hidden.shape
    dim = mixer.head_dim
    shape = (batch, length, -1, dim)
    q, gate = mixer.q_proj(hidden).view(batch, length, -1, 2 * dim).chunk(2, dim=-1)
    q = rms_norm(mixer.q_norm, q.view(shape)).transpose(1, 2)
    k = rms_norm(mixer.k_norm, mixer.k_proj(hidden).view(shape)).transpose(1, 2)
    v = mixer.v_proj(hidden).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    past = cache.get("key")
    previous = past.shape[2] if past is not None else 0
    if past is not None:
        k, v = torch.cat((past, k), dim=2), torch.cat((cache["value"], v), dim=2)
    cache["key"], cache["value"] = k, v
    # Dynamic, unpadded single-sequence cache: a full causal prefill and
    # one-token decoding need no explicit mask. Handle multi-token resumes too.
    mask = None
    if previous and length > 1:
        mask = torch.arange(k.shape[2], device=q.device)[None, :] <= (
            previous + torch.arange(length, device=q.device)[:, None])
    groups = mixer.num_heads // mixer.num_kv_heads
    use_gqa = groups > 1 and mask is None and k.shape[-1] == v.shape[-1] <= 256
    if groups > 1 and not use_gqa:
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
        is_causal=not previous and length > 1, scale=dim ** -0.5, enable_gqa=use_gqa)
    out = out.transpose(1, 2).contiguous().reshape(batch, length, -1)
    return mixer.o_proj(out * torch.sigmoid(gate.reshape(batch, length, -1)))


def layer_forward(layer, hidden, position_embeddings, cache):
    x = rms_norm(layer.input_layernorm, hidden)
    if hasattr(layer, "linear_attn"):
        x = delta_net(layer.linear_attn, x, cache)
    else:
        x = full_attention(layer.self_attn, x, position_embeddings, cache)
    hidden = hidden + x
    x = rms_norm(layer.post_attention_layernorm, hidden)
    mlp = layer.mlp
    return hidden + mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))


def inject(state, decay, write, epsilon):
    retained = state * decay
    if epsilon is not None:
        value, anchor = retained.float(), write.float()
        coefficient = (value * anchor).sum(dim=-1, keepdim=True) / (
            anchor.square().sum(dim=-1, keepdim=True) + epsilon
        )
        retained = (value - coefficient * anchor).to(retained.dtype)
    return retained + write


def loop_epsilon(metadata, checkpoint=None):
    """Use embedded, explicit companion, or released official loop config."""
    config, source = None, None
    for key in ("ace_loop_config_json", "ace_lm_loop_config_json", "loop_config", "loop.config.json"):
        if key in metadata:
            config, source = metadata[key], key
            break
    if config is None:
        sidecar = Path(checkpoint).with_suffix(".loop.json") if checkpoint is not None else None
        path = sidecar if sidecar is not None and sidecar.is_file() else Path(__file__).with_name("insert_loop.json")
        config, source = path.read_text(encoding="utf-8"), path.name
    if isinstance(config, str):
        config = json.loads(config)
    if not isinstance(config, dict) or config.get("layout", [8, 8, 8]) != [8, 8, 8]:
        raise ValueError("Configuration de boucle Flash incorrecte.")
    if config.get("injection") != "orthoinj":
        return None, source
    epsilon = float(config["ortho_eps"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon de boucle Flash incorrect.")
    return epsilon, source


class InsertLM(FlashLM):
    """Same physical weights, isolated official-style autoregressive forward."""

    @torch.no_grad()
    def prepare_reference_table(self):
        # The published release ships no initial_state tensor. ACE creates it
        # on CPU from seed 42. For the shipped official config recreate that
        # exact table, once and after any independent source-audio tokenizer.
        if getattr(self, "released_loop", False) and not getattr(self, "_reference_table_ready", False):
            size, width = self.initial_state.weight.shape
            table = torch.randn(size, width, generator=torch.Generator(device="cpu").manual_seed(42),
                                device="cpu", dtype=torch.float32) / math.sqrt(width)
            self.initial_state.weight.copy_(table.to(dtype=self.initial_state.weight.dtype))
            self._reference_table_ready = True

    def reference_step(self, ids, layers, caches, start, inv):
        x = self.embed_tokens(ids)
        pos = positions(inv, x, start)
        for i, (layer, cache) in enumerate(zip(layers, caches)):
            if 8 <= i < len(layers) - 8 and i % 8 == 0:
                if i == 8:
                    proj = self.projection
                    write = ((x @ proj.weight.T) if type(proj) is nn.Linear else proj(x)) * self.scale
                    state = self.initial_state.weight[start:start + x.shape[1]].to(x.dtype)
                else:
                    state = x
                x = inject(state, self.decay, write, self.ortho_epsilon)
            x = layer_forward(layer, x, pos, cache)
        return rms_norm(self.norm, x[:, -1:])

    def generate_stage(self, prefix, limit, stage, seed, device, dtype, tokenizer,
                       sampling=None, loop_depth=2, plain=None, gain=1.,
                       protect_lyrics=False, guard=None, *, text_history=0,
                       insert_no_end=False, insert_context=None):
        if stage != "music" or insert_context is None:
            return super().generate_stage(prefix, limit, stage, seed, device, dtype, tokenizer,
                sampling, loop_depth, plain, gain, protect_lyrics, guard,
                text_history=text_history, insert_no_end=insert_no_end, insert_context=insert_context)
        if plain is not None:
            raise ValueError("Le guidage de référence n'est pas compatible avec Insérer.")
        recipe = sampling or SAMPLING_DEFAULTS["music"]
        layers = list(self.layers[:8]) + list(self.layers[8:16]) * loop_depth + list(self.layers[16:])
        capacity = self.initial_state.num_embeddings
        if not prefix or len(prefix) >= capacity or len(prefix) + limit > capacity:
            raise ValueError("Partition ou paroles trop longues pour cette durée (24576 tokens).")
        self.prepare_reference_table()
        history = guard.history if guard else []
        offset = guard.resumed + len(history) if guard else 0
        # The suffix is already part of the read prompt, never the penalties.
        penalty_history = list(prefix[len(prefix) - offset + insert_context:]) if offset else []
        caches = [{} for _ in layers]
        inv = inverse_frequencies(self.config, device)
        rng = torch.Generator(device=device).manual_seed(seed)
        ids = torch.tensor([prefix], device=device)
        rows = torch.cat((ids.new_tensor(STOPS), torch.arange(MUSIC_START, VOCAB, device=device)))
        order = torch.arange(VOCAB, device=device)
        start = 0
        stage_start = clock = time.perf_counter()
        for index in range(limit):
            if index % 10 == 0:
                self.progress(stage, offset + index, offset + limit)
            end = start + ids.shape[1]
            hidden = self.reference_step(ids, layers, caches, start, inv)
            start = end
            # HF projects the whole tied vocabulary then masks the stage.
            scores = F.linear(hidden, self.embed_tokens.weight).flatten().float().index_select(0, rows)
            if insert_no_end:
                scores[:len(STOPS)] = -torch.inf
            probs = _insert_probabilities(scores, rows, penalty_history, recipe, order)
            ids = torch.multinomial(probs, 1, generator=rng).view(1, 1)
            token = ids.item()
            if token in STOPS:
                break
            history.append(token)
            penalty_history.append(token)
            if guard:
                if guard.stalled():
                    return None
                if len(history) - guard.run >= guard.next_save:
                    saving = time.perf_counter()
                    guard.save(self, guard.next_save)
                    guard.next_save += 250
                    pause = time.perf_counter() - saving
                    stage_start += pause
                    clock += pause
            if (index + 1) % 250 == 0:
                elapsed = time.perf_counter() - clock
                log.info('ACE Music · music · %d/%d · %.2f codes/s · %.2f× temps réel',
                         offset+index+1, offset+limit, 250/max(elapsed,1e-6), 10/max(elapsed,1e-6))
                if not guard and hasattr(self, 'save_prefix'):
                    saving = time.perf_counter()
                    self.save_prefix([v-MUSIC_START for v in history])
                    stage_start += time.perf_counter()-saving
                clock = time.perf_counter()
        generated = len(history) - (offset - guard.resumed if guard else 0)
        elapsed = time.perf_counter() - stage_start
        log.info('ACE Music · Codes musicaux · %d codes · %.2f s · %.2f codes/s · hors sauvegardes et aperçu',
                 generated, elapsed, generated/max(elapsed,1e-6))
        return [v - MUSIC_START for v in history]
