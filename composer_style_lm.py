"""Composer and Cover. Style conditioning and PyTorch sampling for ACE Music V1 Flash 0.4.3.

Adapted from acemusic/lm/{stages,contract,conditions}.py and
acemusic/backend/pytorch/lm_transformers.py. Copyright ACE Music contributors,
Apache-2.0 (LICENSE_ACE.txt). Uses Studio's packed checkpoint and eager Qwen kernels.
"""
import math
import re

import torch
from torch.nn import functional as F
from safetensors import safe_open

from . import composer_style
from .composer import completed_abc_prefix, parse_cot_metadata, score_metas
from .insert_context import chat, format_condition, prepare_user_prompt
from .insert_lm import InsertLM, inverse_frequencies, loop_epsilon
from .language import MUSIC_START, SAMPLING_DEFAULTS, STOPS, THINK_END, VOCAB, _insert_probabilities


def budget(seconds):
    # With no user duration, ACE lets the LM end the song within its 600 s
    # ceiling. The plan estimate goes to the DiT, not to the sampling limit.
    frames = math.floor((600 if seconds == -1 else seconds) * 25)
    if not 2 <= frames <= 15000:
        raise ValueError('Style · indique une durée de 0,08 à 600 secondes.')
    return frames


def restore_plan(tok):
    # An interrupted composition already has its completed plan. Re-serializing
    # YAML or reapplying direction fields would change the tokenizer input.
    plan = tok['plan']
    return plan, parse_cot_metadata(plan)


def given_score(score, bpm):
    """0.4.3 options.with_tempo for an explicit score, on the local prompt copy only."""
    score = completed_abc_prefix(score.strip() + '\n')
    if not score:
        raise ValueError('Style · la partition doit contenir au moins une mesure complète.')
    if str(bpm or '').strip():
        bpm = float(bpm)
        if not 0.08 <= bpm <= 300:
            raise ValueError('Tempo requis entre 0,08 et 300 BPM.')
        own = score_metas(score).get('bpm')
        if own is None:
            header = re.search(r'^K:', score, re.M)
            if header and not re.search(r'^Q:', score[:header.start()], re.M):
                score = f'{score[:header.start()]}Q:1/4={bpm:.15g}\n{score[header.start():]}'
        elif own > 0 and abs(own - bpm) >= 0.1:
            def moved(line):
                return f'{line[1]}{round(float(line[2]) * bpm / own, 1):.15g}'
            score = re.sub(r'((?:^|\[)Q:\s*(?:\d+/\d+\s*=\s*)?)(\d+(?:\.\d+)?)', moved, score, flags=re.M)
    return score + '\n'


def condition(tok, fields):
    return format_condition(dict(
        caption=fields.get('caption') or tok['caption'], lyrics=tok['lyrics'],
        duration_seconds=tok['duration'], bpm=fields.get('bpm'),
        timesignature=fields.get('timesignature'), keyscale=fields.get('keyscale'),
        vocal_language=fields.get('language')))


def prompts(tok, cfg):
    if 'cover_fields' in tok:
        # Cover accepts an empty description and already normalized its lyrics.
        tok['style_chat'] = composer_style.add_style(tok['chat'], tok['style'], tok['style_placement'])
        return
    # ACE's ABC stage gets the plan but none of the reference tokens.
    user = prepare_user_prompt(tok['caption'], tok['lyrics'])
    plain = chat(user, tok['use_abc'])
    tok['style_chat'] = composer_style.add_style(plain, tok['style'], tok['style_placement'])
    if cfg.get('plan_caption_prompt', cfg.get('planCaptionPrompt', False)) and cfg.get('caption'):
        user = prepare_user_prompt(cfg['caption'], tok['lyrics'], strict=True)
        plain = chat(user, tok['use_abc'])
    tok['chat'] = plain


def music_prompt(tok, plan, score):
    # Rebuild after the ABC stage. An empty, unfinished score changes use_abc.
    prompt = composer_style.add_style(tok['chat'], tok['style'], tok['style_placement'])
    if score:
        plan += '\n<abc>\n' + score + '</abc>'
    return prompt + plan + '\n\n'


class StyleLM(InsertLM):
    """Reuse the eager Qwen/loop forward. No inpainting, suffix or paired guidance."""
    def generate_stage(self, prefix, limit, stage, seed, device, dtype, tokenizer,
                       sampling=None, loop_depth=2, plain=None, gain=1.,
                       protect_lyrics=False, guard=None, *, text_history=0,
                       insert_no_end=False, insert_context=None):
        if plain is not None or protect_lyrics or insert_no_end or insert_context is not None:
            raise ValueError('Style · contexte de génération incompatible.')
        available = self.initial_state.num_embeddings - len(prefix)
        if available <= 0:
            raise ValueError('Style · contexte Flash saturé. Réduis le texte ou la partition.')
        limit = min(limit, available)
        if stage == 'music':
            # Zero suffix. The guard counts only this song's confirmed music
            # IDs. Style codes stay in the prompt, outside the penalty window.
            return super().generate_stage(prefix, limit, stage, seed, device, dtype,
                tokenizer, sampling, loop_depth, guard=guard, insert_context=0)
        if stage not in ('abc', 'plan'):
            raise ValueError('Étape Flash inconnue.')
        recipe = sampling or SAMPLING_DEFAULTS[stage]
        layers = list(self.layers[:8]) + list(self.layers[8:16]) * loop_depth + list(self.layers[16:])
        caches = [{} for _ in layers]
        inv = inverse_frequencies(self.config, device)
        rng = torch.Generator(device=device).manual_seed(seed)
        ids = torch.tensor([prefix], device=device)
        # ACE projects all rows, masks the stage, then samples in vocabulary
        # order with a stable cut. Header corrections count as stage history.
        end = tokenizer.token_to_id('<|endoftext|>') if stage == 'abc' else MUSIC_START
        order = torch.arange(VOCAB, device=device)
        rows = order[:end]
        history = list(prefix[-text_history:]) if text_history else []
        start = 0
        for index in range(limit):
            if index % 10 == 0:
                self.progress(stage, text_history + index, text_history + limit)
            hidden = self.reference_step(ids, layers, caches, start, inv)
            start += ids.shape[1]
            scores = F.linear(hidden, self.embed_tokens.weight).flatten().float()[:end]
            probs = _insert_probabilities(scores, rows, history, recipe, order)
            ids = torch.multinomial(probs, 1, generator=rng).view(1, 1)
            token = ids.item()
            history.append(token)
            if token in STOPS or token == THINK_END:
                break
            if stage == 'abc' and '</abc>' in tokenizer.decode(history, skip_special_tokens=False):
                break
        return history[text_history:]


def load(engine, tok, cfg):
    """Finish the clip once, before the user LM adapter is attached."""
    from .engine import OPS, hydrate, release
    ref = tok['style']
    scope = 'Cover' if 'cover_fields' in tok else 'Composer'
    tokenizer = engine.tok.lm
    composer_style.validate_tokenizer(tokenizer)
    if ({tokenizer.token_to_id('<|endoftext|>'), tokenizer.token_to_id('<|im_end|>')} != set(STOPS)
            or tokenizer.encode('</think>', add_special_tokens=False).ids != [THINK_END]):
        raise ValueError('Style · jetons de fin du checkpoint Flash incompatibles.')

    def model(ck, path):
        lm = hydrate(StyleLM(torch.bfloat16, 'meta', OPS), ck, 'text_encoders.lm.',
                     engine.execution_device, torch.bfloat16, engine.check)
        lm.ortho_epsilon, source = loop_epsilon(ck.metadata() or {}, path)
        lm.released_loop = source == 'insert_loop.json'
        lm.prepare_reference_table()
        return lm

    # As in ACE's independent reference encoder, audio tokenization uses the
    # original LM even if the composition itself runs from an INT8 checkpoint.
    other = ref.get('tokenizer_checkpoint')
    if ref['tokens'] is None and other is not None:
        with safe_open(str(other), framework='pt', device='cpu') as ck:
            reader = model(ck, other)
            try:
                composer_style.listen(ref, reader, tokenizer, engine.progress, engine.check, scope=scope)
            finally:
                del reader
                release()
    lm = model(engine.ck, engine.checkpoint_path)
    if ref['tokens'] is None:
        composer_style.listen(ref, lm, tokenizer, engine.progress, engine.check, scope=scope)
        release()
    prompts(tok, cfg)
    engine.progress(f"{scope} · Style 0.4.3 · {len(ref['tokens'])} codes de référence · {tok['style_placement']}")
    return lm
