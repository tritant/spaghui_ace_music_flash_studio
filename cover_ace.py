"""Opt-in Reprise for Cover. No changes to the Studio, Composer or editing samplers.

ACE Music V1 Flash v0.4.3, acemusic/lm/{stages,contract}.py and
acemusic/backend/pytorch/lm_transformers.py, adapted for the packed Studio LM.
Copyright ACE Music contributors. Apache-2.0, see LICENSE_ACE.txt.
The optional paired Influence B branch is specific to Studio.
"""
import time

import torch
from torch.nn import functional as F
from studio_log import log

from . import composer, composer_style, composer_style_lm
from .guidance import bounded_reference
from .insert_context import chat, prepare_user_prompt
from .insert_lm import inverse_frequencies, loop_epsilon
from .language import MUSIC_START, SAMPLING_DEFAULTS, STOPS, THINK_END, VOCAB, _insert_probabilities


def validate(caption, lyrics, abc, seconds):
    if not caption.lstrip('\ufeff').strip():
        raise ValueError('Reprise ACE · renseigne la description du morceau.')
    if len(caption) + len(lyrics) > 4096:
        raise ValueError('Reprise ACE · limite la description et les paroles à 4 096 caractères au total.')
    if not abc.strip():
        raise ValueError('Reprise ACE · partition manquante.')
    if not .08 <= seconds <= 600:
        raise ValueError('Reprise ACE · durée requise entre 0,08 et 600 secondes.')


def configure(tok, cfg):
    # Keep the original user message for planning. The score is supplied
    # once, at the trained position just before the music tokens.
    tok['ace_cover'] = True
    tok['chat'] = chat(prepare_user_prompt(tok['caption'], tok['lyrics']), True)
    tok['use_abc'] = True
    tok['cover_fields'] = {}  # Cover repeat protection and Style routing
    if cfg['mode'] != 'resume':
        _, given, caption = composer._directions(cfg, tok['abc'], tok['duration'])
        tok['cover_fields'] = given
        tok['cover_caption'] = caption
    if cfg.get('coverPlan') and cfg.get('plan_caption_prompt', cfg.get('planCaptionPrompt', False)):
        caption = ' '.join(str(cfg.get('caption') or '').split())
        if not caption:
            raise ValueError('Reprise ACE · description du plan manquante.')
        tok['music_chat'] = chat(prepare_user_prompt(caption, tok['lyrics'], strict=True), True)


def plan(engine, tok, cfg):
    if cfg['mode'] == 'resume':
        # A partial run owns its exact plan, including wrapping and whitespace.
        return composer_style_lm.restore_plan(tok)
    text, fields, _ = composer._plan(engine, tok, tok['cover_fields'], tok['cover_caption'])
    return text, fields


def music_prompt(tok, text, abc):
    if 'music_chat' in tok:
        tok['chat'] = tok['music_chat']
    if 'style' in tok:
        return composer_style_lm.music_prompt(tok, text, abc)
    return tok['chat'] + text + '\n<abc>\n' + abc + '</abc>\n\n'


def load(engine, tok, cfg):
    from .engine import OPS, hydrate
    if 'style' in tok:
        return composer_style_lm.load(engine, tok, cfg)
    tokenizer = engine.tok.lm
    composer_style.validate_tokenizer(tokenizer)
    if ({tokenizer.token_to_id('<|endoftext|>'), tokenizer.token_to_id('<|im_end|>')} != set(STOPS)
            or tokenizer.encode('</think>', add_special_tokens=False).ids != [THINK_END]):
        raise ValueError('Reprise ACE · jetons de fin du checkpoint Flash incompatibles.')
    lm = hydrate(CoverLM(torch.bfloat16, 'meta', OPS), engine.ck, 'text_encoders.lm.',
                 engine.execution_device, torch.bfloat16, engine.check)
    lm.ortho_epsilon, source = loop_epsilon(engine.ck.metadata() or {}, getattr(engine, 'checkpoint_path', None))
    lm.released_loop = source == 'insert_loop.json'
    lm.prepare_reference_table()
    return lm


class CoverLM(composer_style_lm.StyleLM):
    """Use ACE's full-vocabulary sampler even when no Style clip is set.

    The normal plan and music stages use exactly the same implementation
    as Style. Only Studio's optional audio guidance needs a second context.
    """
    def generate_stage(self, prefix, limit, stage, seed, device, dtype, tokenizer,
                       sampling=None, loop_depth=2, plain=None, gain=1.,
                       protect_lyrics=False, guard=None, **kwargs):
        if plain is None:
            return super().generate_stage(prefix, limit, stage, seed, device, dtype,
                tokenizer, sampling, loop_depth, guard=guard, **kwargs)
        if stage != 'music' or guard is None:
            raise ValueError('Reprise ACE · contexte de guidage incorrect.')
        if max(len(prefix), len(plain)) + limit > self.initial_state.num_embeddings:
            raise ValueError('Reprise ACE · raccourcis la référence B ou la partition.')
        # Each context keeps its own positions, KV and recurrent state. Only B
        # differs between the two prefixes. Sample once and feed both branches.
        recipe = sampling or SAMPLING_DEFAULTS['music']
        layers = list(self.layers[:8]) + list(self.layers[8:16]) * loop_depth + list(self.layers[16:])
        inv = inverse_frequencies(self.config, device)
        rows = torch.cat((torch.tensor(STOPS, device=device), torch.arange(MUSIC_START, VOCAB, device=device)))
        order = torch.arange(VOCAB, device=device)
        rng = torch.Generator(device=device).manual_seed(seed)
        offset = guard.resumed + len(guard.history)
        history = list(prefix[-offset:]) if offset else []
        main = [{} for _ in layers]
        base = [{} for _ in layers]
        ids = torch.tensor([prefix], device=device)
        other = torch.tensor([plain], device=device)
        start = base_start = 0
        clock = time.perf_counter()
        for index in range(limit):
            if index % 10 == 0:
                self.progress(stage, offset + index, offset + limit)
            guided = self.reference_step(ids, layers, main, start, inv)
            baseline = self.reference_step(other, layers, base, base_start, inv)
            start += ids.shape[1]
            base_start += other.shape[1]
            both = F.linear(torch.cat((guided, baseline)), self.embed_tokens.weight)
            with_b, without_b = both.flatten(1).float().index_select(1, rows).unbind()
            scores = (bounded_reference(without_b, with_b, gain) if protect_lyrics
                      else without_b + gain * (with_b - without_b))
            probs = _insert_probabilities(scores, rows, history, recipe, order)
            ids = other = torch.multinomial(probs, 1, generator=rng).view(1, 1)
            token = ids.item()
            if token in STOPS:
                break
            history.append(token)
            guard.history.append(token)
            if guard.stalled():
                return None
            if len(guard.history) - guard.run >= guard.next_save:
                start_save = time.perf_counter()
                guard.save(self, guard.next_save)
                guard.next_save += 250
                clock += time.perf_counter() - start_save
            if (index + 1) % 250 == 0:
                elapsed = time.perf_counter() - clock
                log.info('ACE Music · Cover · Reprise ACE + Influence B Studio · %d/%d · %.2f codes/s',
                         offset + index + 1, offset + limit, 250 / max(elapsed, 1e-6))
                clock = time.perf_counter()
        return [v - MUSIC_START for v in guard.history]
