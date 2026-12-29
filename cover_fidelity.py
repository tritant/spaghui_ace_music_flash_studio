"""Optional score guidance for the music codes of a Studio cover only."""
import torch
from studio_log import log

from .guidance import bounded_reference, prompts
from .language import MUSIC_START, SAMPLING_DEFAULTS, _MusicRepeatGuard


def _contexts(tok, plan, context):
    """Keep the plan, words and any Style turn identical in both prompts."""
    chat = tok['chat']
    marker = '# Reference\nnone\nuse_abc: '
    head, sep, tail = chat.rpartition(marker)
    if not sep or not tail.startswith('true<|im_end|>'):
        raise ValueError('Cover · le contexte de la partition ABC est incomplet.')
    chat = head + sep + 'false' + tail[4:]
    plain = dict(tok, chat=chat, use_abc=False, abc='')
    if 'style' in tok:
        from .composer_style_lm import music_prompt
        comparison = music_prompt(plain, plan, '')
    else:
        comparison = chat + plan + '\n\n'
    tokenizer = tok['tokenizer'].lm
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    codes = tok.get('reference_codes')
    if not codes:
        return encode(context), encode(comparison)
    ab = prompts(tok, context, tokenizer, codes)
    b = prompts(plain, comparison, tokenizer, codes)
    if tok['reference_gain'] == 1. and not tok.get('protect_lyrics'):
        return ab, b
    return ab, encode(context), b, encode(comparison)


class _InfluenceBatch:
    """One decode batch for ABC+B, ABC, B and neither. Sample only once."""
    def __init__(self, prefixes, fidelity, gain, protect):
        self.prefixes = prefixes
        self.gaps = tuple(len(prefixes[0]) - len(p) for p in prefixes)
        if min(self.gaps) < 0:
            raise ValueError('Cover · référence trop courte pour le guidage ABC.')
        self.fidelity, self.gain, self.protect = fidelity, gain, protect

    def prefill(self, lm, hidden, layers, caches, freqs, limit):
        # Prefill each unpadded prompt with its own positions and DeltaNet state.
        # Then align KV write pointers without ever attending to left padding.
        self.offsets = torch.tensor(self.gaps, device=hidden.device)[:, None]
        outputs = [hidden]
        for row, prefix in enumerate(self.prefixes[1:], 1):
            lm.progress('')
            other = [dict(capacity=len(prefix) + limit) for _ in layers]
            ids = torch.tensor([prefix], device=hidden.device)
            outputs.append(lm.step(ids, layers, other, 0, tuple(f[:len(prefix)] for f in freqs)))
            for dest, src in zip(caches, other, strict=True):
                recurrent = 'tail' in dest
                for key in (('tail', 'state') if recurrent else ('key', 'value')):
                    if row == 1:
                        first = dest[key]
                        dest[key] = first.new_empty((4, *first.shape[1:]))
                        if recurrent:
                            dest[key][:1].copy_(first)
                        else:
                            dest[key][:1, :, :dest['pos']].copy_(first[:, :, :dest['pos']])
                    if recurrent:
                        dest[key][row:row+1].copy_(src[key])
                    else:
                        dest[key][row:row+1, :, self.gaps[row]:dest['pos']].copy_(src[key][:, :, :src['pos']])
                src.clear()
        caches[0]['cover_batch'] = self
        return torch.cat(outputs)

    def rotary(self, freqs, start, end):
        return tuple(torch.stack([f[start-g:end-g] for g in self.gaps])[:, None] for f in freqs)

    def attention(self, kernel):
        def attend(q, k, v, mask=None):
            return torch.cat([kernel(q[i:i+1], k[i:i+1, :, g:], v[i:i+1, :, g:])
                              for i, g in enumerate(self.gaps)])
        return attend

    def mix(self, scores):
        # Apply B independently on each side, including the lyrics safeguard.
        ab, a, b, neutral = scores.unbind()
        if self.protect:
            with_score = bounded_reference(a, ab, self.gain)
            without_score = bounded_reference(neutral, b, self.gain)
        else:
            with_score = a + self.gain * (ab - a)
            without_score = neutral + self.gain * (b - neutral)
        return without_score + self.fidelity * (with_score - without_score)


def _style_pair(lm, prefix, limit, stage, seed, device, dtype, tokenizer,
                sampling, loop_depth, *, plain, gain, guard):
    """Keep Style's eager forward and full-vocabulary sampler on both sides.

    Adapted from the Studio's paired Cover sampler and ACE Music Flash's
    lm_transformers.py (ACE Music contributors, Apache-2.0, LICENSE_ACE.txt).
    """
    from .insert_lm import inverse_frequencies
    from .language import STOPS, VOCAB, _insert_probabilities
    layers = list(lm.layers[:8]) + list(lm.layers[8:16]) * loop_depth + list(lm.layers[16:])
    inv = inverse_frequencies(lm.config, device)
    order = torch.arange(VOCAB, device=device)
    rows = torch.cat((order.new_tensor(STOPS), order[MUSIC_START:]))
    rng = torch.Generator(device=device).manual_seed(seed)
    offset = guard.resumed + len(guard.history)
    history = prefix[-offset:] if offset else []
    caches = [[{} for _ in layers] for _ in range(2)]
    positions = [0, 0]
    inputs = [torch.tensor([p], device=device) for p in (prefix, plain)]
    for i in range(limit):
        if i % 10 == 0:
            lm.progress(stage, offset + i, offset + limit)
        states = []
        for j, ids in enumerate(inputs):
            states.append(lm.reference_step(ids, layers, caches[j], positions[j], inv))
            positions[j] += ids.shape[1]
        logits = torch.nn.functional.linear(torch.cat(states), lm.embed_tokens.weight)
        a, b = logits.flatten(1).float().index_select(1, rows).unbind()
        probs = _insert_probabilities(b + gain * (a - b), rows, history, sampling, order)
        choice = torch.multinomial(probs, 1, generator=rng).view(1, 1)
        token = choice.item()
        if token in STOPS:
            break
        inputs = [choice, choice]
        history.append(token)
        guard.history.append(token)
        if guard.stalled():
            return None
        if len(guard.history) - guard.run >= guard.next_save:
            guard.save(lm, guard.next_save)
            guard.next_save += 250
    return [v - MUSIC_START for v in guard.history]


def sample(engine, tok, plan, context, target, seed, fidelity):
    lm = engine.lm
    contexts = _contexts(tok, plan, context)
    if max(map(len, contexts)) + target > lm.initial_state.num_embeddings:
        raise ValueError('Cover · contexte Flash dépassé. Raccourcis la référence, la durée ou la partition.')
    device = torch.device(engine.execution_device)
    sampling = tok.get('sampling', {}).get('music') or SAMPLING_DEFAULTS['music']
    earlier = [MUSIC_START + v for v in engine.prefix]
    guard = _MusicRepeatGuard(sampling, len(earlier))
    engine.progress(f'Cover · Fidélité ABC ×{fidelity:g} · {len(contexts)} contextes')
    for attempt in range(guard.retries + 1):
        # Restore the same confirmed music in every branch, including retries.
        history = earlier + guard.history
        prefixes = tuple(p + history for p in contexts)
        args = (prefixes[0], target - len(history), 'music', (seed + attempt) % 2**64,
                device, engine.dtype, tok['tokenizer'].lm, sampling, tok.get('loop_depth', 2))
        if len(prefixes) == 4:
            batch = _InfluenceBatch(prefixes, fidelity, tok['reference_gain'], tok.get('protect_lyrics', False))
            result = lm.generate_stage(*args, guard=guard, cover_batch=batch)
        elif 'style' in tok:
            result = _style_pair(lm, *args, plain=prefixes[1], gain=fidelity, guard=guard)
        else:
            result = lm.generate_stage(*args, plain=prefixes[1], gain=fidelity, guard=guard)
        if result is not None:
            return result
        count = guard.resumed + len(guard.history)
        log.warning('ACE Music · Cover · %d codes identiques consécutifs après %d codes', guard.limit, count)
        lm.progress('')
        guard.save(lm, len(guard.history))
        if attempt == guard.retries:
            raise RuntimeError('Cover interrompu après trois reprises du même passage répétitif. Essaie une autre seed.')
        lm.progress(f'Cover · reprise après {count} codes · {attempt+1}/{guard.retries}')
