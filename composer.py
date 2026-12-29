"""Composer only. Plan and automatic ABC controls adapted for Studio's native LM.

Adapted 2026-12-27 from ACE-Music/ACE-Music-V1-Flash, 1a47292463b82d1329c7da219e3c8da0ecd96541,
acemusic/options.py, lm/contract.py and lm/stages.py.
Copyright ACE Music contributors. Apache-2.0, see LICENSE_ACE.txt.
"""
from __future__ import annotations

import math
import re
from typing import Any

import yaml

from .cover import language_code, score_lf
from .score_validation import ScoreError, _require_flash_score

PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")


def score_metas(abc: str) -> dict:
    """Key, metre and tempo of an ABC score, written the way the plan writes them.

    The plan spells keys as "B♭ major" or "F# minor", gives the metre as its numerator and the
    tempo in quarter notes per minute. A header the plan has no spelling for is left out. The
    key's mode may stand apart ("K:D minor") and the tempo may name its note value ("Q:3/8=180")
    or stand alone in quarter notes ("Q:60"), as the song page reads them; a header neither form
    matches is left out.
    """
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)\s*(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * (4 * int(tempo[1]) / int(tempo[2]) if tempo[1] else 1)
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def metre_fraction(text) -> tuple[int, int] | None:
    """A time signature as beats and note value: "3/4", or "6" alone, which is 6/8.

    None for anything a score's header could not hold.
    """
    written = re.fullmatch(r"\s*(\d{1,2})\s*(?:/\s*(\d{1,2})\s*)?", str(text or ""))
    if not written:
        return None
    beats = int(written[1])
    value = int(written[2]) if written[2] else 8 if beats in (6, 9, 12) else 4
    return (beats, value) if beats and value in (1, 2, 4, 8, 16) else None


def score_header(options: dict) -> dict:
    """The lines of a score's header that the request's metre, tempo and key fix (M, Q, K).

    The reverse of ``score_metas``. A value a header has no spelling for is left out.
    """
    lines = {}
    metre = metre_fraction(options.get("timesignature"))
    if metre:
        lines["M"] = f"{metre[0]}/{metre[1]}"
    if options.get("bpm"):
        lines["Q"] = f"1/4={format(float(options['bpm']), '.15g')}"
    key = re.fullmatch(
        r"([A-Ga-g])\s*([#♯b♭]?)\s*(m|min|minor|maj|major)?", str(options.get("keyscale") or "").strip(), re.I
    )
    if key:
        minor = key[3] and (key[3] == "m" or key[3].lower() in ("min", "minor"))
        lines["K"] = key[1].upper() + key[2].replace("♯", "#").replace("♭", "b") + ("m" if minor else "")
    return lines


def usable_caption(value: Any) -> str | None:
    """Accept text conditions only; missing CoT captions are optional metadata."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


def plan_language_text(language: str) -> str:
    """One language code as the plan's YAML reads it back: "no" must stay a string, not False."""
    return yaml.safe_dump({"language": language}, allow_unicode=True).removeprefix("language: ").rstrip("\n")


def extract_cot(text: str) -> tuple[str, bool]:
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"CoT YAML must be a mapping, got {type(parsed).__name__}")
    result: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        if key == "timesignature":
            value = str(value)
        result[key] = value
    return result


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Change only one YAML value of the plan, or add the field when the plan has none.

    Preserve caption wrapping, key order, whitespace, and the trained think boundary.
    """

    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    body = cot_text[start:end]
    try:
        node = yaml.compose(body)
    except yaml.YAMLError as error:
        # A ValueError, so the plan stage retries as it does for any malformed plan.
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("CoT YAML must be a mapping")
    matches = [(k, v) for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"CoT YAML has duplicate {key} fields")
    if matches:
        # Replace the whole `key: value` span. An empty value has no space after the colon,
        # and a block scalar's span ends with its line break; both must survive the splice.
        name, field = matches[0]
        begin, finish = start + name.start_mark.index, start + field.end_mark.index
        line_break = "\n" if cot_text[begin:finish].endswith("\n") else ""
        return cot_text[:begin] + f"{key}: {value}{line_break}" + cot_text[finish:]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def replace_cot_caption(cot_text: str, caption: str) -> str:
    """Put a given description in the plan, wrapped as the model writes it (PyYAML's dump)."""

    dumped = yaml.safe_dump({"caption": caption}, allow_unicode=True, sort_keys=False)
    return replace_cot_field(cot_text, "caption", dumped[len("caption: ") :].rstrip("\n"))


def completed_abc_prefix(text):
    """Recover only through the last emitted measure separator."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end() :]
    # Comments and quoted chord names can contain bar characters.
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda match: " " * len(match[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[: header.end() + boundary]


def given_plan_prefix(text, given):
    """Where the plan written so far departs from the given field values.

    ``text`` is the plan as written (``<think>`` onwards), ``given`` maps plan fields to the
    text of their given value. Returns the plan cut at the first given field that is missing
    or written differently, with that field written as given, for the model to go on from;
    None when every given field reads as given.
    """
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            # A missing field goes before the first field that follows it in the plan.
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


SCORE_FIELDS = ("bpm", "keyscale", "timesignature")


def plan_following_score(plan, score, given):
    """The plan with the tempo, key and metre its score states, where the request gave none.

    The model writes the plan before the score, and when it chooses these values itself the
    two can disagree (issue #188): a plan in 2 over a score in 4/4, or 176 BPM over Q:1/4=86.
    The music tokens are written after both, the DiT reads the plan's values and the score is
    what is exported, so the score's header decides. A value the request gave stays, since it
    was already written into the plan. Returns None when nothing changes.
    """
    written = parse_cot_metadata(plan)
    followed = plan
    for key, value in score_metas(score).items():
        if key in SCORE_FIELDS and key not in given and str(written.get(key)) != str(value):
            followed = replace_cot_field(followed, key, str(value))
    return None if followed == plan else followed


# The voices every score declares between its tempo and its key.
SCORE_VOICES = (
    'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\n'
)
# Tokens to sample for the header lines the request leaves open, and how often to try.
HEADER_TOKENS, HEADER_TRIES = 24, 4


def score_opening(text, header):
    """A score's first lines, with those in ``header`` (M, Q, K) as given and the others as written.

    The model often writes the metre, tempo or key usual for the style, whatever the plan says,
    and the notes follow the header. Returns the opening and whether it holds every given line;
    while it does not, the model writes the next one.
    """
    written = {m[1]: m[0] for m in re.finditer(r"(?m)^([MLQ]):.*\n", text)}
    left = set(header)
    opening = "X:1\nT:\n"
    for name in "MLQ":
        if not left:
            return opening, True
        if name in header:
            opening += f"{name}:{header[name]}\n"
            left.remove(name)
        elif name in written:
            opening += written[name]
        else:
            return opening, False
    if left:
        opening += f"{SCORE_VOICES}K:{header['K']}\n"
    return opening, True


def _directions(cfg, score, duration):
    # The plan takes the numerator only. Keep the written fraction until
    # score_opening has actually passed it to the ABC sampler.
    options = score_metas(score) if score else {}
    for key in ("bpm", "keyscale", "timesignature"):
        value = str(cfg.get(key) or "").strip()
        if not value:
            continue
        if re.search(r"[\r\n]|</?think>|<\|[^|]*\|>", value):
            raise ValueError("Direction musicale incorrecte.")
        if key == "bpm":
            value = float(value)
            if not 0.08 <= value <= 300:
                raise ValueError("Tempo requis entre 0,08 et 300 BPM.")
        if key == "timesignature":
            # Studio projects used to store plain numerators, sometimes as floats.
            value = re.sub(r"^(\d+)\.0+$", r"\1", value)
            if not metre_fraction(value):
                raise ValueError("Signature rythmique incorrecte. Exemple : 6/8.")
        options[key] = value
    given = {k: str(int(v) if isinstance(v, float) and v.is_integer() else v)
             for k, v in options.items()}
    metre = metre_fraction(options.get("timesignature"))
    if metre:
        given["timesignature"] = str(metre[0])
    language = language_code(cfg.get("language"))
    if language:
        given["language"] = plan_language_text(language)
    if duration > 0:
        given["duration"] = format(duration, ".15g")
    caption = " ".join(str(cfg.get("caption") or "").split())
    if caption and (not usable_caption(caption) or len(caption) > 2048 or
                    re.search(r"</?think>|<\|[^|]*\|>", caption)):
        raise ValueError("Description du plan incorrecte (2 048 caractères maximum).")
    return options, given, caption


def _sample(engine, tok, stage, prompt, written, limit, seed):
    # Flash encodes stage prefix and retained IDs separately. The limit
    # includes the tokens already written, including a forced header.
    tokenizer = tok["tokenizer"].lm
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    kept = tokenizer.encode(written, add_special_tokens=False).ids if written else []
    if len(kept) >= limit:
        raise ValueError("Contexte du plan ou de la partition trop long.")
    tail = engine.lm.generate_stage(
        prefix + kept, limit - len(kept), stage, seed % (2**64),
        engine.execution_device, engine.dtype, tokenizer,
        tok["sampling"].get(stage), tok["loop_depth"], text_history=len(kept),
    )
    return tokenizer.decode(kept + tail, skip_special_tokens=False)


def _finish_plan(plan, caption, natural):
    if caption:
        plan = replace_cot_caption(plan, caption)
    fields = parse_cot_metadata(plan)
    value = fields.get("duration")
    if isinstance(value, bool) or value is None or not math.isfinite(float(value)):
        raise ValueError("Durée absente ou incorrecte dans le plan.")
    seconds = float(value)
    if natural:
        seconds = max(30, min(600, seconds))
        if seconds != float(value):
            plan = replace_cot_field(plan, "duration", format(seconds, ".15g"))
            fields = parse_cot_metadata(plan)
    return plan, fields, seconds


def _plan(engine, tok, given, caption):
    natural = "duration" not in given
    manual = tok["plan"].strip()
    if manual:
        # Studio can also accept a complete, user-edited plan. Never sample
        # over it. Only explicit controls take precedence over its text.
        body = manual.removeprefix("<think>").removesuffix("</think>").strip()
        plan = "<think>\n" + body + "\n</think>"
        for key in PLAN_FIELDS:
            if key in given:
                plan = replace_cot_field(plan, key, given[key])
        if natural and "duration" not in parse_cot_metadata(plan):
            plan = replace_cot_field(plan, "duration", "30")
        return _finish_plan(plan, caption, natural)

    for attempt in range(5):
        seed = tok["seed"] + attempt * 1_000_003
        prefix = f"<think>\nbpm: {given['bpm']}\n" if "bpm" in given else ""
        for correction in range(len(given) + 1):
            # Flash 0.4.3 gives the clip to the planner. ABC keeps the plain chat.
            text = _sample(engine, tok, "plan", tok.get("style_chat", tok["chat"]), prefix, 1024, seed)
            try:
                plan, complete = extract_cot(text)
                if not complete:
                    raise ValueError("Le modèle n’a pas terminé le plan.")
                forced = given_plan_prefix(plan, given)
                if forced is None:
                    return _finish_plan(plan, caption, natural)
                if correction == len(given):
                    raise ValueError("Les contraintes du plan n’ont pas été conservées.")
                prefix = forced
            except (TypeError, ValueError):
                if attempt == 4:
                    raise
                break


def _automatic_score(engine, tok, plan, options):
    prompt = tok["chat"] + plan + "\n<abc>\n"
    header = score_header(options)
    text = ""
    if header:
        for attempt in range(HEADER_TRIES):
            text, ready = score_opening(text, header)
            if ready or attempt == HEADER_TRIES - 1:
                break
            size = len(tok["tokenizer"].lm.encode(text, add_special_tokens=False).ids)
            text = _sample(engine, tok, "abc", prompt, text, size + HEADER_TOKENS, tok["seed"])
    text = _sample(engine, tok, "abc", prompt, text, 8192, tok["seed"])
    score, closed, _ = score_lf(text).partition("</abc>")
    if not closed:
        score = completed_abc_prefix(score)
        if not score:
            return ""
        score += "\n"
    # Retain Studio's two-staff contract for the editor and saved projects.
    _require_flash_score(score)
    return score


def prepare(engine, tok, cfg, abc):
    options, given, caption = _directions(cfg, abc, tok["duration"])
    plan, fields, seconds = _plan(engine, tok, given, caption)
    tok["duration"] = seconds
    if cfg["mode"] == "compose":
        _, lyric = engine.conditions(tok, fields)
        if len(tok["tokenizer"].dit.encode(lyric, add_special_tokens=False).ids) > 2048:
            raise ValueError("Paroles trop longues pour Flash (2 048 tokens maximum). Raccourcis le texte.")
    if tok["use_abc"] and not abc and cfg["mode"] != "plan":
        abc = _automatic_score(engine, tok, plan, options)
        if not abc:
            if cfg["mode"] == "score":
                raise ScoreError("La partition ne contient aucune mesure complète.")
            engine.progress("Composer · aucune mesure complète, poursuite sans partition")
            tok["use_abc"] = False
            tok["chat"] = tok["chat"].replace("use_abc: true<|im_end|>", "use_abc: false<|im_end|>")
        else:
            followed = plan_following_score(plan, abc, given)
            if followed is not None:
                plan = followed
                fields = parse_cot_metadata(plan)
    return plan, fields, seconds, abc
