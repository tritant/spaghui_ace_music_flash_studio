"""Pair a music prompt with its no-reference counterpart for guided sampling."""
import torch
from .layers import attention


def protect_lyrics(cfg,lyrics,gain):
    from .cover import has_words
    composing=cfg.get('mode')=='compose' or (cfg.get('mode')=='resume' and cfg.get('composerResume'))
    options=cfg.get('composeInfluence',{}) if composing else cfg
    return (gain>0 and options.get('influenceLyrics',False) is True
            and not cfg.get('instrumental') and has_words(lyrics))


def bounded_reference(baseline,guided,gain):
    """Scale the protected curve from zero to the previous full-scale result.

    Half the gain keeps the reference character. Bound the other half using
    log probabilities so a global bias cannot saturate every candidate.
    """
    half=0.5*gain
    delta=guided-baseline
    evidence=guided.log_softmax(-1)-baseline.log_softmax(-1)
    return baseline+half*delta+half*evidence.clamp(-0.5,0.5)


def prompts(tokens,prefix,tokenizer,codes):
    # Split the template, never a marker from the song plan or score.
    chat=tokens['chat']
    before,marker,after=chat.rpartition('# Reference\nnone\nuse_abc:')
    if not marker or not prefix.startswith(chat):
        raise ValueError('Le modèle ne contient pas l’entrée de référence Flash.')
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    from .language import MUSIC_START
    return (encode(before+'# Reference\n')+[MUSIC_START+v for v in codes]
            +encode('\nuse_abc:'+after+prefix[len(chat):]))


def check_context(tokens,context,tokenizer,reference,target,capacity):
    # The target already includes any codes restored from a partial generation.
    fixed=len(prompts(tokens,context,tokenizer,[]))
    available=capacity-fixed-target
    frames=len(reference['codes'] if 'codes' in reference else reference['latents'])
    if available<25:
        raise ValueError('Contexte Flash insuffisant pour B. Réduis la durée du morceau ou la partition.')
    if frames>available:
        # Offer a duration rounded down to the actual 0.1 s control step.
        seconds=(available*10//25)/10
        raise ValueError(f'Contexte Flash dépassé. Pour ce morceau, sélectionne au maximum {seconds:g} s de B '
                         'ou réduis la durée du morceau. Aucun extrait coupé automatiquement.')


def pair(caches,plain,gap):
    """Align KV writes at the right edge. Never feed padding through DeltaNet."""
    if gap<=0:
        raise ValueError('Référence audio trop courte pour le guidage.')
    for a,b in zip(caches,plain,strict=True):
        if 'tail' in a:
            for name in ('tail','state'):
                a[name]=torch.cat((a[name],b[name]))
        else:
            assert a['pos']==b['pos']+gap
            for name in ('key','value'):
                original=a[name]
                both=original.new_empty((2,*original.shape[1:]))
                both[:1,:,:a['pos']].copy_(original[:,:,:a['pos']])
                both[1:,:,gap:a['pos']].copy_(b[name][:,:,:b['pos']])
                a[name]=both
        b.clear()
    caches[0]['gap']=gap


def paired_attention(gap, kernel=attention):
    def attend(q,k,v,mask=None):
        return torch.cat((kernel(q[:1],k[:1],v[:1]),
                          kernel(q[1:],k[1:,:,gap:],v[1:,:,gap:])))
    return attend
