"""Insertion-only LM state, adapted from ACE Music V1 Flash 0.4.2.

acemusic/engine.py describe_again, session.py replace, lm/stages.py run_stages
and lm/contract.py. ACE Music contributors, Apache-2.0 (LICENSE_ACE.txt).
Native Studio stores raw music codes; each maps losslessly to one LM ID.
Older takes have no saved text-prefix IDs: restore their original prompt from
the saved generation settings, score and plan where available.
"""
import hashlib
import json
import math
import logging
import re
from difflib import SequenceMatcher

from . import section
from .composer import parse_cot_metadata,replace_cot_field,replace_cot_caption as replace_caption
from .language import MUSIC_START,VOCAB,STOPS

log=logging.getLogger(__name__)
SYSTEM_PROMPT="# Instruction\nGenerate audio semantic tokens based on the given conditions:"
STATE_VERSION=1


def inherit_lm_settings(cfg, old):
    """Keep the saved song's LM settings, not the current editor controls."""
    from .language import SAMPLING_DEFAULTS
    recipe = old.get("musicSampling")
    if recipe is None and isinstance(old.get("sampling"), dict):
        source = old["sampling"].get("music")
        if isinstance(source, dict):
            recipe = [source.get(k, v) for k,v in zip(
                ("top_k","top_p","temperature","window","penalty"), SAMPLING_DEFAULTS["music"])]
    cfg["musicSampling"] = list(recipe if recipe is not None else SAMPLING_DEFAULTS["music"])
    cfg["depth"] = old.get("depth", old.get("loop_depth", 2))
    cfg["loraLM"] = old.get("loraLM", "")
    cfg["loraLMStrength"] = old.get("loraLMStrength", 1)
    cfg["plan_caption_prompt"] = old.get("plan_caption_prompt", old.get("planCaptionPrompt", False))
    cfg["plan_caption"] = old.get("plan_caption", old.get("caption", ""))


def inherit_render_settings(cfg, old):
    """Match Session._retake_options for the source renderer and its adapters.

    The native Studio uses separate controls for each generation mode. Older
    saves can have only the generic solver/steps. Do not copy UI or timing
    fields (duration, source, zoom, next_line, lyrics, Hissyfilter, etc.).
    """
    from .rendering import origin as render_origin
    kind=render_origin(old)
    key=kind if kind in ("compose","cover") else "edit"
    solver=old.get(key+"Solver",old.get("solver",old.get("sampler","midpoint")))
    if solver in ("euler16","euler50"):
        default=50 if solver=="euler50" else 16
        solver="euler"
    else:
        default=15 if solver=="ab3" else 16
    steps=old.get(key+"Steps",old.get("steps",default))
    cfg.update(editSolver=solver,editSteps=steps,
               loraDiT=old.get("loraDiT",""),loraDiTStrength=old.get("loraDiTStrength",1),
               cfg_scale=old.get("cfg_scale",1))
    # A missing model name on a legacy recording is not evidence that Auto
    # was used. Keep the current selection in this case.
    model=old.get("model")
    if isinstance(model,str) and model.strip() and model!="auto":
        cfg["model"]=model


def validate_insert_options(cfg):
    # The official v0.4.3 DiT refuses any other scale, not a second CFG pass.
    scale=cfg.get("cfg_scale")
    try:
        scale=1.0 if scale in (None,"") else float(scale)
    except (ValueError,TypeError):
        scale=None
    if scale!=1:
        raise ValueError("ACE Flash · Insérer : le DiT officiel exige CFG = 1.")
    cfg["cfg_scale"]=1.0
    # The new passage always needs the language model, including its LoRA.
    cfg.pop("lmComplete",None)


def validate_tokenizer(tokenizer):
    """Check that the repacked checkpoint uses the actual released ID map."""
    first=MUSIC_START
    for raw in (0,1,17,1024,32767):
        if tokenizer.token_to_id(f"<|{raw:05d}|>")!=first+raw:
            raise ValueError("Checkpoint Flash : plage des codes musicaux incompatible avec Insérer.")
    # Qwen's released stop IDs are EOS/end-of-text and im_end. The local
    # tokenizers library has no eos_token_id config; validate both spellings.
    if {tokenizer.token_to_id("<|endoftext|>"),tokenizer.token_to_id("<|im_end|>")}!=set(STOPS):
        raise ValueError("Checkpoint Flash : tokens de fin incompatibles avec Insérer.")


# Intentionally insertion-only departure from contract.lyrics_around_section:
# a newly requested instrumental passage is NOT a heading of the next verse.
# Leave ordinary verse/chorus/intro tags on the official path.
_INSTRUMENTAL_TAG=re.compile(
    r"\b(?:solo|instrumental(?:e)?|interlude|instrumental\s+break|breakdown)\b",re.IGNORECASE)


def instrumental_boundary(old,new,next_line):
    """Index after an unambiguous *new* instrumental directive, or None.

    Match meaningful lines independently of blank lines, using a line diff so
    a pre-existing solo is never relocated on a later edit. Only interpret
    edits whose new text is tags, not a verse with newly written words.
    For a selected resume line the directive must be in the tag run directly
    before it. Pure-instrumental songs use the official sentinel line 1.
    """
    lines=new.splitlines()
    def indexed(text):
        return [(i,section._strip_line_marks(line)) for i,line in enumerate(text.splitlines())
                if section._strip_line_marks(line)]
    before,after=indexed(old),indexed(new)
    edits=[]
    for op,_,_,start,end in SequenceMatcher(None,[t for _,t in before],
                                            [t for _,t in after],autojunk=False).get_opcodes():
        if op in ("insert","replace"):
            edits.extend(after[start:end])
    if not edits or any(not section.is_instrumental_lyric(t) for _,t in edits):
        return None
    tags=[i for i,t in edits if _INSTRUMENTAL_TAG.search(t)]
    if not tags:
        return None
    # More than one distant newly added solo is ambiguous. A contiguous
    # run of instrumental directives is fine.
    if any(not section.is_instrumental_lyric(t) for t in lines[tags[0]:tags[-1]+1]):
        return None
    boundary=tags[-1]+1
    if next_line and not section.is_instrumental_lyric(new):
        following=max(0,min(next_line-1,len(lines)))
        if following<boundary or any(not section.is_instrumental_lyric(t) for t in lines[boundary:following]):
            return None
    return boundary


def instrumental_prompt(new,boundary,with_suffix):
    """Keep the original order of each side and put the new directive last."""
    lines=new.splitlines()
    before="\n".join(lines[:boundary]).strip()
    after="\n".join(lines[boundary:]).strip()
    return "\n\n".join(t for t in ((after,before) if with_suffix else (before,)) if t)


def _meta_text(value):
    # Exact acemusic/lm/conditions.py formatting; no impact on other modes.
    if value is None or (isinstance(value,float) and math.isnan(value)):
        return "N/A"
    text=str(value).strip()
    return "N/A" if text in ("","-1","None","none","null","N/A") else text


def make_condition(edit,lyrics,previous=None):
    """Retain the source's actual DiT conditioning, update text and duration."""
    from .edit_language import dit_language
    meta=edit.meta
    previous=previous or {}
    caption=previous.get("caption") or meta.get("caption") or edit.source_caption
    if not isinstance(caption,str):
        caption=edit.source_caption
    return dict(caption=caption,lyrics=lyrics,duration_seconds=edit.seconds,
                bpm=previous.get("bpm",meta.get("bpm")),
                timesignature=previous.get("timesignature",meta.get("timesignature")),
                keyscale=previous.get("keyscale",meta.get("keyscale")),
                vocal_language=dit_language(previous.get("vocal_language",meta.get("language")),lyrics))


def render_condition(edit):
    """Use a temporary instrumental DiT condition, not a saved song prompt."""
    condition=edit.insert_state["condition"]
    if not getattr(edit,"insert_instrumental",False):
        return condition
    description=edit.insert_instrumental_description
    caption="Instrumental passage only. No vocals, no singing."
    if description:
        caption+=" "+description
    log.info("ACE Music · Insérer · DiT instrumental expérimental · zxx")
    return {**condition,"caption":caption,"lyrics":"[Instrumental]","vocal_language":"zxx"}


def format_condition(condition):
    from .language import INSTRUCTION
    from .edit_language import dit_language
    metre=_meta_text(condition.get("timesignature"))
    if metre!="N/A":
        metre=metre.replace("time signature","").strip() or "N/A"
    metadata=(f"- bpm: {_meta_text(condition.get('bpm'))}\n"
              f"- timesignature: {metre}\n"
              f"- keyscale: {_meta_text(condition.get('keyscale'))}\n"
              f"- duration: {math.ceil(condition['duration_seconds'])} seconds\n")
    prompt=f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{condition['caption']}\n\n# Metas\n{metadata}<|endoftext|>\n"
    language=dit_language(condition.get("vocal_language"),condition["lyrics"])
    lyric=f"# Languages\n{language}\n\n# Lyric\n{condition['lyrics']}<|endoftext|>\n"
    return prompt,lyric


def lm_caption(caption, settings, lyrics):
    # The official flag is opt-in. Studio's "Description du plan" alone
    # never substitutes the LM description, and no new UI field is added.
    flag = settings.get("plan_caption_prompt", settings.get("planCaptionPrompt", False))
    if flag is None:
        flag = False
    if type(flag) is not bool:
        raise ValueError("plan_caption_prompt doit être un booléen.")
    if not flag:
        return caption
    description = " ".join(str(settings.get("plan_caption", settings.get("caption", "")) or "").split())
    if not description or description.lower() in ("n/a","none","null","unknown","-1") or len(description)>2048:
        raise ValueError("plan_caption_prompt nécessite une description du plan valide.")
    import re
    if re.search(r"</?think>|<\|[^|]*\|>", description):
        raise ValueError("La description du plan contient des marqueurs du modèle.")
    prepare_user_prompt(description,lyrics,strict=True)
    return description


def prepare_user_prompt(caption,lyrics,*,strict=False,preserve_instrumental=False):
    """ACE Music lm/contract.py: the normalized, bounded user prompt."""
    caption=caption.lstrip("\ufeff").strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized_lyrics=lyrics.lstrip("\ufeff").replace("\r\n","\n").replace("\r","\n")
    normalized_lyrics="\n".join(line.strip() for line in normalized_lyrics.splitlines())
    if not preserve_instrumental and section.is_instrumental_lyric(normalized_lyrics):
        normalized_lyrics="[Instrumental]"
    prompt=f"# Caption\n{caption}\n\n# Lyric\n{normalized_lyrics}\n"
    if strict and len(prompt)>4096:
        raise ValueError("The description and lyrics must fit 4096 characters with their headings")
    return prompt[:4096]


def chat(user,use_abc):
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}<|im_end|>\n"
            "<|im_start|>assistant\n")


def resolve_caption(cfg,current,source_caption,lyrics):
    """Optional caption of the new version, never the source audio's text."""
    value=cfg.get("insertCaption","") if current else ""
    if not isinstance(value,str):
        raise ValueError("Description de l’insertion incorrecte.")
    value=value.strip()
    cfg["insertCaption"]=value
    if not value or value==source_caption:
        return source_caption
    # Keep Studio's existing text budget and the trained plan delimiters.
    if len(value)+len(lyrics)>4000:
        raise ValueError("Limite la nouvelle description et les paroles à 4 000 caractères au total.")
    if re.search(r"</?think>|<\|[^|]*\|>",value):
        raise ValueError("La description de l’insertion contient des marqueurs du modèle.")
    # describe_again clears the old description override; the new caption
    # is the conditioning in the LM, the CoT and the DiT.
    for name in ("plan_caption","plan_caption_prompt","planCaptionPrompt"):
        cfg.pop(name,None)
    return value


def description_changed(edit):
    return getattr(edit,"insert_caption",edit.source_caption)!=edit.source_caption


def replace_duration(plan,seconds):
    # The checkpoint's CoT duration is in seconds (0.4.2). Replace the
    # YAML node, not an arbitrary matching line in the plan's text.
    if not math.isfinite(seconds) or not 0<seconds<=600 or math.floor(seconds*25+1e-8)<2:
        raise ValueError("Durée du plan Flash incorrecte.")
    return replace_cot_field(plan,"duration",format(seconds,".15g"))


def music_id_count(ids,frames):
    """ACE's retained-ID split, including any separators between music IDs."""
    if not frames:
        return 0
    count=0
    for position,token in enumerate(ids,1):
        count+=MUSIC_START<=token<VOCAB
        if count==frames:
            return position
    raise ValueError("La position dépasse l’historique des codes Flash.")


def encode(tokenizer,text):
    return list(tokenizer.encode(text,add_special_tokens=False).ids)


def fingerprint(tokenizer):
    return hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()


def valid_ids(ids,limit=24576):
    return (isinstance(ids,list) and len(ids)<=limit and
            all(type(i) is int and 0<=i<VOCAB for i in ids))


def saved_state(edit,tokenizer_id):
    """A private checkpoint is usable only for these exact codes and text."""
    origin=edit.insert_origin
    if not origin["native"] or not origin["saved"]:
        return None
    try:
        state=json.loads(origin["saved"])
        if (not isinstance(state,dict) or state.get("version")!=STATE_VERSION or
                state.get("tokenizer")!=tokenizer_id or state.get("caption")!=edit.source_caption or
                state.get("lyrics")!=edit.source_lyrics or state.get("published_plan")!=origin["plan"] or
                not valid_ids(state.get("prefix")) or not state["prefix"] or not valid_ids(state.get("ids")) or
                [i-MUSIC_START for i in state["ids"] if MUSIC_START<=i<VOCAB]!=edit.codes or
                not isinstance(state.get("plan"),str) or not isinstance(state.get("abc"),bool)):
            return None
        # A corrupt private file must not replace the source's valid CoT.
        parse_cot_metadata(state["plan"])
        condition=state.get("condition")
        if (not isinstance(condition,dict) or condition.get("lyrics")!=edit.source_lyrics or
                not isinstance(condition.get("caption"),str) or
                any(not isinstance(condition.get(key),(str,int,float,type(None)))
                    for key in ("bpm","timesignature","keyscale","vocal_language"))):
            state.pop("condition",None)
        return state
    except (ValueError,TypeError,KeyError,AttributeError):
        return None


def original_state(edit,engine,tok,tokenizer):
    """Session._music_state / encoded_state from Studio's persisted assets."""
    origin=edit.insert_origin
    tokenizer_id=fingerprint(tokenizer)
    old=origin["settings"]
    plan=origin["plan"]
    caption,lyrics=edit.source_caption,edit.source_lyrics
    described=description_changed(edit)
    # The source IDs and exact plan are needed even when its description
    # changes, but the old text prefix is not: describe_again discards it.
    effective=caption if described else lm_caption(caption,old,lyrics)
    stored=saved_state(edit,tokenizer_id)
    if stored:
        if not described:
            if stored.get("lm_caption",caption)!=effective:
                stored.update(prefix=None,abc=False)
            stored["lm_caption"]=effective
        return stored
    native=origin["native"]
    abc=origin["abc"] if native else ""
    if old.get("autoABC") is False and "abc" in old and not old.get("abc"):
        # A later transcription is not the score used to generate the audio.
        abc=""
    use_abc=bool(abc or (native and old.get("autoABC",True)))
    if native and not described:
        log.info("ACE Music · Insérer · reconstruction du contexte ancien à partir du plan et des paramètres enregistrés")
        # Template used by Studio's original generator (not the new
        # draft). A previously generated source may predate this checkpoint.
        from .rendering import origin as render_origin
        if render_origin(old)=="compose":
            from .cover import normalized
            lyrics=normalized(lyrics)
        if old.get("instrumental") or not lyrics.strip():
            lyrics="[Instrumental]"
        source_chat=engine.tok.tokenize_with_weights(effective,lyrics=lyrics,
                         use_abc=use_abc,abc=abc)["chat"]
        source_prefix=source_chat+plan+("\n<abc>\n"+abc+"</abc>" if abc else "")+"\n\n"
        prefix=encode(tokenizer,source_prefix)
    else:
        # Official uploads have no original LM prompt. Their encoded codes
        # are retained, and the LM constructs the prefix from the description.
        prefix=None
        use_abc=False
    return dict(version=STATE_VERSION,tokenizer=tokenizer_id,caption=caption,lm_caption=effective,
                lyrics=edit.source_lyrics,plan=plan,abc=use_abc,prefix=prefix,
                ids=[MUSIC_START+token for token in edit.codes])


def music(edit,engine,tok,seed):
    """Run only the official section-generation branch, keeping exact IDs.

    The suffix precedes the retained head in the model's read context, but
    deliberately lives in the text prefix, outside the repetition history.
    After sampling, restore the original (unrotated) prefix and append the
    original suffix IDs, just like finish_section_tokens.
    """
    tokenizer=tok["tokenizer"].lm
    state=original_state(edit,engine,tok,tokenizer)
    s=edit.section
    codes=edit.codes
    head,tail=codes[:s.start],codes[s.end:]
    head_end,tail_start=(music_id_count(state["ids"],frame) for frame in (s.start,s.end))
    head_ids,tail_ids=state["ids"][:head_end],state["ids"][tail_start:]
    lyrics=tok["lyrics"]
    effective=state.get("lm_caption",state["caption"])
    described=description_changed(edit)
    if described:
        # Official engine.describe_again (0.4.3): a changed caption replaces
        # the source plan's caption, clears the score and any old LM override,
        # and conditions the regenerated audio. Do not edit the source asset.
        effective=edit.insert_caption
        state.update(caption=effective,lm_caption=effective,
                     plan=replace_caption(state["plan"],effective),
                     lyrics=lyrics,abc=False,prefix=None)
        condition=dict(state.get("condition") or {})
        condition.update(caption=effective,caption_source="given")
        state["condition"]=condition
        log.info("ACE Music · Insérer · nouvelle description · conditionnement LM, plan et DiT")
    elif edit.insert_origin["settings"].get("plan_caption_prompt",edit.insert_origin["settings"].get("planCaptionPrompt",False)):
        prepare_user_prompt(effective,lyrics,strict=True)
    if lyrics!=state["lyrics"]:
        # A lyrics-only edit invalidates the ABC and prefix, never the CoT.
        state.update(lyrics=lyrics,abc=False,prefix=None)
    if state["prefix"] is None:
        text=prepare_user_prompt(effective,lyrics)
        state["prefix"]=encode(tokenizer,chat(text,state["abc"])+state["plan"]+"\n\n")
    prompt=state["prefix"]
    boundary=instrumental_boundary(edit.source_lyrics,lyrics,edit.next_line)
    with_suffix=bool(edit.next_line and tail)
    if boundary is not None:
        # Keep the new tag at the *end* of the temporary LM prompt even
        # on fully instrumental songs. With context disabled, do not feed
        # the future lyrics at all; the retained audio still follows.
        around=instrumental_prompt(lyrics,boundary,with_suffix)
        log.info("ACE Music · Insérer · consigne instrumentale en fin de prompt · contexte suivant %s",
                 "actif" if with_suffix else "désactivé")
        if not with_suffix:
            text=prepare_user_prompt(effective,around,strict=True,preserve_instrumental=True)
            prompt=encode(tokenizer,chat(text,False)+state["plan"]+"\n\n")
    elif with_suffix:
        around=section.lyrics_around_section(lyrics,edit.next_line)
    if with_suffix:
        try:
            text=prepare_user_prompt(effective,around,strict=True,preserve_instrumental=boundary is not None)
        except ValueError:
            if boundary is not None:
                raise
            log.warning("ACE Music · Insérer · paroles trop longues pour le contexte suivant")
        else:
            meta=parse_cot_metadata(state["plan"])
            # New Studio and official plans have a finite duration. Old
            # imports may lack it; their actual encoded length is known.
            value=meta.get("duration",edit.total/25)
            if isinstance(value,bool) or not math.isfinite(float(value)):
                raise ValueError("Durée du plan Flash incorrecte.")
            length=float(value) or edit.total/25
            longer=max(length,min(round(length*1.5),600))
            if length<=0:
                raise ValueError("Durée du plan Flash incorrecte.")
            plan=replace_duration(state["plan"],longer)
            prompt=encode(tokenizer,chat(text,False)+plan+"\n\n")+[MUSIC_START+i for i in tail]
    # The previous sampler implementation already matches the 0.4.2 music
    # probability distribution and retry policy. Keep it, now with the true
    # head IDs as the history instead of the suffix+head concatenation.
    fresh=[]
    stage_tok=dict(tok,insert_prompt_ids=prompt,insert_context=0,insert_recoveries=0)
    for attempt in range(7):
        engine.prefix=head+fresh
        stage_tok["insert_history_ids"]=head_ids+[MUSIC_START+i for i in fresh]
        if attempt==6:
            engine.progress("Insérer · fin prématurée · génération à durée imposée")
            stage_tok["insert_no_end"]=True
        fresh+=engine._run_stage(stage_tok,"","music",len(stage_tok["insert_history_ids"])+s.frames-len(fresh),seed+1+attempt)
        if len(fresh)==s.frames:
            state["ids"]=head_ids+[MUSIC_START+i for i in fresh]+tail_ids
            condition=state.get("condition") or {}
            state["condition"]=make_condition(edit,lyrics,condition)
            if condition.get("caption_source"):
                state["condition"]["caption_source"]=condition["caption_source"]
            edit.insert_state=state
            return head+fresh+tail
        if len(fresh)>s.frames:
            raise ValueError("Flash a dépassé la durée d’insertion demandée.")
        fresh=fresh[:max(0,len(fresh)-50*(attempt+1))]
    raise ValueError("Flash termine le morceau dans la sélection. Essaie une autre seed ou une sélection plus courte.")
