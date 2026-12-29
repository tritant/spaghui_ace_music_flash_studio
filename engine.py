"""One resident stage at a time. No external service."""
import gc
import time
from studio_log import log
import math
from types import SimpleNamespace
import torch
from torch import nn
import yaml
from safetensors import safe_open
from .layers import Qwen35Config, Qwen35Transformer
from .language import AceMusicFlashTokenizer, FlashLM, Stages, StageSampling, SAMPLING_DEFAULTS
from .dit import AceMusicFlashDiT
from .decoder import AceMusicFlashDecoder
from .cover import score_lf
from .rendering import LABELS,origin
from .score_validation import _require_flash_score, ScoreError
from . import adapters



class Embedding(nn.Embedding):
    def forward(self,ids,out_dtype=None):
        return super().forward(ids).to(dtype=out_dtype or self.weight.dtype)


OPS=SimpleNamespace(Embedding=Embedding,Linear=nn.Linear,Conv1d=nn.Conv1d)


def hydrate(model,ck,prefix,device,dtype,check):
    """Populate meta tensors directly, preserving quantized projection storage."""
    keys=set(ck.keys())
    for i,(name,module) in enumerate(list(model.named_modules())):
        root=prefix+name
        if i%16==0:
            check()
        if root+'.comfy_quant' not in keys:
            continue
        if not isinstance(module,(nn.Linear,nn.Embedding)):
            raise ValueError('Quantification non prise en charge : '+root)
        from diffusion.convrot import ConvRotLinear
        proj=ConvRotLinear.from_checkpoint(ck,root)
        if tuple(proj.weight.shape)!=tuple(module.weight.shape):
            raise ValueError('Dimensions incompatibles : '+root)
        if isinstance(module,nn.Embedding):
            # The LM shares the embedding table with the output head.
            from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout as Layout
            proj=proj.to(device)
            params=Layout.Params(scale=proj.scale,orig_dtype=dtype,orig_shape=proj.weight.shape,
                                 convrot=True,convrot_groupsize=proj.group_size)
            target=torch.empty(proj.weight.shape,device=device,dtype=dtype)
            for start in range(0,len(target),4096):
                check()
                ids=torch.arange(start,min(start+4096,len(target)),device=device)
                target[start:start+4096]=Layout.dequantize_embedding(proj.weight,params,ids)
            module.weight=nn.Parameter(target,requires_grad=False)
        else:
            model.set_submodule(name,proj.to(device))
    state={}
    for i,(name,param) in enumerate(model.state_dict().items()):
        if i%16==0:
            check()
        if not param.is_meta:
            state[name]=param
            continue
        key=prefix+name
        if key not in keys:
            raise ValueError('Poids Flash absent : '+key)
        value=ck.get_tensor(key)
        if not value.is_floating_point() or value.shape!=param.shape:
            raise ValueError('Poids incompatible : '+key)
        keep=name.endswith(('A_log','dt_bias','silence_latents','refiner_scale'))
        state[name]=value.to(device=device,dtype=torch.float32 if keep else dtype)
    model.load_state_dict(state,strict=True,assign=True)
    return model.eval()


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def schedule(model,conditions,count,steps,method,seed,device,dtype,progress):
    def flow(state,time):
        return model(state.to(dtype),torch.tensor([time],device=device),*conditions).float()
    if method=='midpoint':
        from .cover_midpoint import midpoint
        return midpoint(count,seed,device,steps,flow,progress)
    x=torch.randn((1,128,count),generator=torch.Generator().manual_seed(seed)).to(device)
    previous=[]
    h=-1./steps
    for i in range(steps):
        progress('DiT',i,steps)
        t=1+i*h
        v=flow(x,t)
        if method=='euler':
            update=v
        elif i==0:
            update=flow(x+v*(h/2),t+h/2)
        elif i==1:
            update=(3*v-previous[0])/2
        else:
            update=(23*v-16*previous[0]+5*previous[1])/12
        previous=[v,*previous[:1]]
        x=x+h*update
    return x


def sampling(cfg):
    out={}
    for k,default in SAMPLING_DEFAULTS.items():
        a,b,c,d,e=map(float,cfg.get(k+'Sampling',default))
        if not(0<=a<=300000 and 0<=b<=1 and 0<=c<=5 and 0<=d<=8192 and 0.1<=e<=3):
            raise ValueError('Sampling incorrect : '+k)
        out[k]=StageSampling(int(a),b,c,int(d),e)
    return out


class Engine(Stages):
    def __init__(self,ck,device,progress):
        self.ck,self.execution_device,self.progress=ck,device,progress
        self.dtype=torch.bfloat16 if device.type=='cuda' else torch.float32
        self.check=lambda:progress('',0,0)

    def tower(self,name,text,limit,*,tower_cls=Qwen35Transformer):
        ids=self.tok.dit.encode(text,add_special_tokens=False).ids
        if len(ids)>limit:
            log.warning('ACE Music · %s tronqué à %d tokens',name,limit)
        tower=tower_cls(Qwen35Config(hidden_size=1024,intermediate_size=3584),'meta',self.dtype,OPS)
        hydrate(tower,self.ck,'text_encoders.'+name+'.',self.execution_device,self.dtype,self.check)
        return tower(torch.tensor([ids[:limit]],device=self.execution_device),self.dtype)

    def run(self,cfg,abc,seed,seconds,prefix,ready,reference=None):
        from .cover import code_count,meter_value
        self.ready=ready
        abc=score_lf(abc)
        self.adapters=adapters.prepare(cfg,self.ck,self.check)
        meta=self.ck.metadata() or {}
        names=['ace_lm_tokenizer_json','ace_dit_tokenizer_json']
        self.tok=AceMusicFlashTokenizer(tokenizer_data={
            k:meta[k] if k in meta else self.ck.get_tensor('text_encoders.'+k) for k in names})
        caption=cfg['prompt'].strip()
        lyrics='[Instrumental]' if cfg.get('instrumental') else cfg['lyrics'].strip() or '[Instrumental]'
        kind=origin(cfg)
        ace_cover=kind=='cover' and cfg.get('coverMethod')=='ace'
        fidelity=1.
        if kind=='cover' and cfg.get('coverMethod','studio')=='studio':
            fidelity=cfg.get('coverAbcFidelity',1.)
            if type(fidelity) not in (int,float) or not 1<=fidelity<=3:
                raise ValueError('Cover · choisis une fidélité à la partition ABC entre 1 et 3.')
        if ace_cover:
            from . import cover_ace
            cover_ace.validate(caption,lyrics,abc,seconds)
        elif len(caption)+len(lyrics)>4000:
            raise ValueError('Réduis la description et les paroles à 4000 caractères au total.')
        style=(reference if kind in ('compose','cover') and reference is not None
               and reference.get('kind')=='style' else None)
        composer=kind in ('compose','plan','score')
        if composer:
            from .cover import normalized,language_code,has_words
            lyrics=normalized(lyrics)
        # The Partition tab shares two commands. Keep its flow, retakes and
        # checkpoint resumes separate from fresh Composer requests.
        composing=(cfg['mode']=='compose' or
                   (cfg['mode'] in ('plan','score') and cfg.get('tab','Composer')=='Composer'))
        plan_only=composing and cfg['mode']=='plan' and not abc
        tok=self.tok.tokenize_with_weights(caption,lyrics=lyrics,seed=seed,duration=seconds,abc=abc,
                plan='' if cfg['mode']=='plan' else cfg.get('plan',''),use_abc=not plan_only and (cfg.get('autoABC',True) or cfg['mode']=='score'),
                sampling=sampling(cfg),loop_depth=max(1,min(4,int(cfg.get('depth',2)))))
        if kind=='compose':
            tok['compose_render']=True
        if style is not None or ace_cover:
            from . import composer_style_lm as style_lm
        if style is not None:
            if abc and cfg['mode']=='compose':
                abc=tok['abc']=style_lm.given_score(abc,cfg.get('bpm'))
            tok['style']=style
            options=cfg if kind=='cover' else cfg['composeInfluence']
            tok['style_placement']=options.get('stylePlacement','slot')
            tok['style_budget']=style_lm.budget(seconds)
        if ace_cover:
            cover_ace.configure(tok,cfg)
        elif cfg.get('coverFormat'):
            from .cover import constraints,finish
            tok['cover_fields']=constraints(cfg,abc,seconds)
        device,dtype=self.execution_device,self.dtype
        if cfg['mode']=='retake' and cfg.get('flashEdit'):
            tok['flash_edit']=True
            tok['lyrics']=cfg['lyrics'].strip()
            if reference.kind=='insert':
                from .insert_context import validate_tokenizer
                validate_tokenizer(self.tok.lm)
            return self.edit_song(reference,tok,cfg,seed)
        if cfg.get('lmComplete') and prefix:
            # Style also needs the saved reference latent and codes in the DiT.
            if not tok['plan'].strip():
                raise ValueError('Plan de reprise manquant.')
            plan,fields=style_lm.restore_plan(tok) if style is not None or ace_cover else self._plan(tok)
            if seconds<=0:
                tok['duration']=fields['duration']=min(600,max(1,float(fields.get('duration',30))))
            ready(plan,abc,prefix)
            return self.render_codes(prefix,tok,fields,cfg,seed)
        self.progress('LM',0,1)
        if ace_cover:
            self.lm=cover_ace.load(self,tok,cfg)
        elif style is not None:
            # The reference tokenizer always runs on the bare LM before user LoRAs.
            self.lm=style_lm.load(self,tok,cfg)
        else:
            self.lm=hydrate(FlashLM(dtype,'meta',OPS),self.ck,'text_encoders.lm.',device,dtype,self.check)
        lm_pairs=self.adapters.pop('LM',{})
        lm_dtype=torch.bfloat16 if style is not None or ace_cover else dtype
        adapters.apply(self.lm,lm_pairs,device,lm_dtype)
        lm_targets=tuple(lm_pairs)
        del lm_pairs
        self.lm.progress=self.progress
        self.lm.music_graphs_enabled=cfg.get('musicGraphs',True)
        self.lm.abc_motifs=cfg.get('abcMotifs',True)
        self.prefix=prefix
        if composing:
            from .composer import prepare
            plan,fields,seconds,abc=prepare(self,tok,cfg,abc)
        elif ace_cover:
            plan,fields=cover_ace.plan(self,tok,cfg)
        elif style is not None and cfg['mode']=='cover':
            # Keep A's score and Cover's constraints. Apply B once per chat,
            # leaving the plain prompt intact for the music stage.
            plan,fields=self._plan(dict(tok,chat=tok['style_chat']))
        elif style is not None:
            # Resume the same prompt and score even with automatic duration.
            plan,fields=style_lm.restore_plan(tok)
        else:
            plan,fields=self._plan(tok)
        if seconds<=0:
            try:
                seconds=float(fields.get('duration',30))
            except (TypeError,ValueError):
                seconds=30
            seconds=tok['duration']=min(600,max(1,seconds))
            fields['duration']=seconds
        if cfg.get('coverFormat') or ace_cover:
            if not ace_cover and (style is None or cfg['mode']!='resume'):
                plan=finish(fields,cfg,tok)
            _,actual=style_lm.condition(tok,fields) if style is not None or ace_cover else self.conditions(tok,fields)
            token_count=len(self.tok.dit.encode(actual,add_special_tokens=False).ids)
            if token_count>2048:
                raise ValueError('Paroles trop longues pour Flash (2 048 tokens maximum). Raccourcis le texte.')
            log.info('ACE Music · Cover · langue %s · %d caractères · %d tokens paroles · BPM %s · mesure %s · %s',
                     fields.get('language','auto'),len(lyrics),token_count,fields.get('bpm','?'),
                     fields.get('timesignature','?'),fields.get('keyscale','?'))
        elif not composing and style is None:
            if composer and cfg.get('composeScore')=='abc' and abc:
                # The automatic plan has not seen the score yet. Respect a
                # supplied plan and the explicit direction fields below.
                from .cover import score_fields
                for name,value in score_fields(abc).items():
                    if not tok['plan'].strip() or not fields.get(name):
                        fields[name]=value
            for k in ('bpm','keyscale','language','timesignature','caption'):
                if composer and (not str(cfg.get(k) or '').strip() or
                                 (k=='language' and str(cfg[k]).strip().lower()=='auto')):
                    continue
                if cfg.get(k):
                    fields[k]=cfg[k]
            if composer:
                # The music LM and the DiT must agree on whether this is sung.
                fields['language']=(language_code(fields.get('language')) or 'en') if has_words(lyrics) else 'zxx'
                for key in ('bpm','timesignature'):
                    if cfg.get(key) and str(cfg[key]).strip():
                        value=str(cfg[key]).strip()
                        if key=='timesignature':
                            fields[key]=meter_value(value)
                            continue
                        try:
                            number=float(value)
                        except ValueError:
                            number=0
                        if not math.isfinite(number) or number<=0:
                            raise ValueError('Vérifie le tempo et les temps par mesure.')
                        fields[key]=int(number) if number.is_integer() else number
                if cfg['mode'] not in ('plan','score'):
                    _,actual=self.conditions(tok,fields)
                    if len(self.tok.dit.encode(actual,add_special_tokens=False).ids)>2048:
                        raise ValueError('Paroles trop longues pour Flash (2 048 tokens maximum). Raccourcis le texte.')
            plan='<think>\n'+yaml.safe_dump(fields,allow_unicode=True,sort_keys=False,width=100000 if composer else 80).strip()+'\n</think>'
        if not composing and style is None and tok['use_abc'] and not abc and cfg['mode']!='plan':
            abc=score_lf(self._abc(tok,plan,8192))
            try:
                _require_flash_score(abc)
            except ScoreError as error:
                raise ScoreError(str(error)+' Relance la génération avec une autre seed.') from error
        ready(plan,abc,[])
        if cfg['mode'] in ('plan','score'):
            return None
        if ace_cover:
            context=cover_ace.music_prompt(tok,plan,abc)
            target=style_lm.budget(seconds)
        elif style is not None:
            context=style_lm.music_prompt(tok,plan,abc)
            target=tok['style_budget']
        else:
            context=tok['chat']+plan+('\n<abc>\n'+abc+'</abc>' if abc else '')+'\n\n'
            target=max(1,code_count(seconds))
        if reference is not None and style is None and len(prefix)<target:
            from .guidance import check_context,protect_lyrics
            check_context(tok,context,self.tok.lm,reference,target,self.lm.initial_state.num_embeddings)
            from .influence import tokens
            with adapters.original_for_reference(self.lm,lm_targets):
                tok['reference_codes']=tokens(self.lm,self.tok.lm,reference,device,lm_dtype,self.progress)
            tok['reference_gain']=reference['strength']/50.
            tok['protect_lyrics']=protect_lyrics(cfg,lyrics,tok['reference_gain'])
            if tok['protect_lyrics']:
                self.progress('Influence B · priorité aux paroles · guidage limité')
            release()
        def partial(new):
            seq=prefix+new
            ready(plan,abc,seq,partial=True)
            if style is None and cfg.get('preview') and len(new)==250 and seconds>14 and not prefix:
                self.progress('Aperçu de 10 s')
                ready(plan,abc,seq,partial=True,preview=self.render_codes(seq,tok,fields,cfg,seed,preview=True))
                release()
        self.lm.save_prefix=partial
        try:
            if fidelity>1 and (abc or '').strip() and len(prefix)<target:
                from .cover_fidelity import sample
                codes=prefix+sample(self,tok,plan,context,target,seed+1,fidelity)
            else:
                codes=prefix+(self._run_stage(tok,context,'music',target,seed+1) if len(prefix)<target else [])
        finally:
            del self.lm.save_prefix
        if not codes:
            raise ValueError('Aucun code musical produit.')
        ready(plan,abc,codes)
        del self.lm
        release()
        return self.render_codes(codes,tok,fields,cfg,seed)

    def edit_song(self,edit,tok,cfg,seed):
        device,dtype=self.execution_device,self.dtype
        if edit.codes is None and edit.tokenizer_checkpoint is not None:
            self.progress('LM',0,1)
            with safe_open(str(edit.tokenizer_checkpoint),framework='pt',device='cpu') as ck:
                self.lm=hydrate(FlashLM(dtype,'meta',OPS),ck,'text_encoders.lm.',device,dtype,self.check)
                try:
                    self.lm.progress=self.progress
                    edit.tokenize(self)
                finally:
                    del self.lm
                    release()
        # The audio tokenizer installs its own temporary adapter before the user's LoRA.
        if edit.codes is None or edit.kind not in ('vary','cut'):
            self.progress('LM',0,1)
            lm_cls=FlashLM
            if edit.kind=='insert':
                from .insert_lm import InsertLM, loop_epsilon
                lm_cls=InsertLM
            self.lm=hydrate(lm_cls(dtype,'meta',OPS),self.ck,'text_encoders.lm.',device,dtype,self.check)
            try:
                self.lm.progress=self.progress
                self.lm.music_graphs_enabled=cfg.get('musicGraphs',True)
                if edit.kind=='insert':
                    self.lm.ortho_epsilon,source=loop_epsilon(self.ck.metadata() or {},getattr(self,'checkpoint_path',None))
                    self.lm.released_loop=source=='insert_loop.json'
                    log.info('ACE Music · Insérer · LM PyTorch officiel BF16/FP32 · boucle %s · profondeur %s',
                             source,tok.get('loop_depth',2))
                if edit.codes is None:
                    edit.tokenize(self)
                if edit.kind not in ('vary','cut'):
                    adapters.apply(self.lm,self.adapters.pop('LM',{}),device,dtype)
                codes=edit.music(self,tok,seed)
            finally:
                del self.lm
                release()
        else:
            codes=edit.music(self,tok,seed)
        if edit.kind=='vary':
            log.info('ACE Music · Variation · force %g %% · %d codes conservés · %s · seed %d%s',
                     edit.strength*100,len(codes),
                     'bruit seul au départ' if edit.strength==1 else 'latent source et bruit au départ',
                     seed,' (même seed que la source)' if seed==edit.source_seed else '')
        self.ready(edit.plan,edit.abc,codes)
        if edit.section and edit.section.cut_edge:
            audio=edit.edge()
            self.ready.latent=edit.output_latent
            return audio
        return self.render_codes(codes,tok,edit.meta,cfg,seed,edit=edit)

    def render_codes(self,codes,tok,fields,cfg,seed,preview=False,edit=None):
        # The short preview runs in the middle of music sampling. Keep its
        # cancellation checks without reporting final-render stages twice.
        progress=(lambda *_: self.check()) if preview else self.progress
        dit_cls, tower_cls = AceMusicFlashDiT, Qwen35Transformer
        style=tok.get('style')
        if style is not None or (edit is not None and edit.kind in ('vary','cut','insert')):
            from .variation_dit import VariationDiT, VariationTextTower
            dit_cls, tower_cls = VariationDiT, VariationTextTower
        if edit is not None and edit.kind=='vary':
            from .timeline import WINDOW_FRAMES,HOP
            windows=1+math.ceil(max(0,len(codes)-WINDOW_FRAMES)/HOP)
            log.info('ACE Music · Variation · %d fenêtre(s) DiT · %d codes maximum · %d de recouvrement',
                     windows,WINDOW_FRAMES,WINDOW_FRAMES-HOP)
            # The host tracks one DiT stage followed by one decoder stage.
            # Keep each counter continuous across windows of different sizes.
            completed={'DiT':0,'Décodage':0}
            def progress(label,done=0,total=0):
                if label in completed and total:
                    index=completed[label]
                    self.progress(label,index*total+done,windows*total)
                    if done==total:
                        completed[label]+=1
                else:
                    self.progress(label,done,total)
        device,dtype=self.execution_device,self.dtype
        if style is not None or tok.get('ace_cover'):
            from .composer_style_lm import condition
            prompt,lyric=condition(tok,fields)
        elif edit is not None and edit.kind=='insert':
            from .insert_context import format_condition,render_condition
            prompt,lyric=format_condition(render_condition(edit))
        else:
            prompt,lyric=self.conditions(tok,fields)
        progress('Encodage',0,2)
        text=self.tower('prompt_encoder',prompt,512,tower_cls=tower_cls)
        progress('Encodage',1,2)
        words=self.tower('lyrics_encoder',lyric,2048,tower_cls=tower_cls)
        release()
        progress('DiT',0,1)
        model=hydrate(dit_cls('meta',dtype,OPS),self.ck,'model.diffusion_model.',device,dtype,self.check)
        adapters.apply(model,self.adapters.get('DiT',{}),device,dtype)
        kind=origin(cfg)
        label=LABELS.get(kind)
        if edit is not None:
            method,steps=edit.method,edit.steps
            calls=2*steps if method=='midpoint' else steps+int(method=='ab3')
            log.info('ACE Music · Édition Flash · DiT · %s · %d pas · %d évaluations par fenêtre',
                     'Midpoint · ACE' if method=='midpoint' else method.upper(),steps,calls)
        elif label:
            method,steps=cfg[kind+'Solver'],cfg[kind+'Steps']
            calls=2*steps if method=='midpoint' else steps+int(method=='ab3')
            log.info('ACE Music · %s · DiT · %s · %d pas · %d évaluations',
                     label,'Midpoint' if method=='midpoint' else method.upper(),steps,calls)
        elif kind=='retake' and 'editSolver' in cfg:
            method,steps=cfg['editSolver'],cfg['editSteps']
        else:
            # Old interrupted jobs retain the renderer used for their preview.
            method,steps=cfg.get('solver','ab3'),max(1,min(100,int(cfg.get('steps',15))))
        if style is not None:
            from .composer_style_dit import render_style
            x=render_style(model,text,words,codes,style,steps,method,seed,device,dtype,progress)
            self.ready.latent=x[0].T.float().cpu().contiguous().numpy()
        elif edit is not None:
            from .edit_flow import render_window
            def render(part,**kwargs):
                conditions=model.prepare(text,words,torch.tensor([part],device=device),len(part),
                                         streaming=kwargs.get('streaming',False))
                result=render_window(model,conditions,len(part),steps,method,seed,device,dtype,progress,**kwargs)
                return result[0].T.float().cpu().contiguous().numpy()
            edit.diffuse(codes,render)
            self.ready.latent=edit.output_latent
            del render
        else:
            conditions=model.prepare(text,words,torch.tensor([codes],device=device),len(codes))
            x=schedule(model,conditions,len(codes),steps,method,seed,device,dtype,progress)
            if not preview and label:
                self.ready.latent=x[0].T.float().cpu().contiguous().numpy()
            del conditions
        del model,text,words
        release()
        progress('Décodage',0,1)
        begin=time.perf_counter()
        varying=edit is not None and edit.kind=='vary'
        cutting=edit is not None and edit.kind=='cut'
        inserting=edit is not None and edit.kind=='insert'
        if varying or cutting or inserting:
            from .variation_decoder import VariationDecoder
            decoder=VariationDecoder(self.ck,device,hydrate,self.check)
            log.info('ACE Music · %s · Décodeur ACE %s · iSTFT stéréo FP32',
                     'Insérer' if inserting else 'Couper' if cutting else 'Variation',
                     'FP16' if decoder.half else 'FP32')
        else:
            with torch.device('meta'):
                decoder=AceMusicFlashDecoder(nn)
            hydrate(decoder,self.ck,'vae.',device,torch.float32,self.check)
        if device.type=='cuda':
            torch.cuda.current_stream(device).synchronize()
        loaded=time.perf_counter()
        def decoded(done,total):
            progress('Décodage',done,total)
        if varying:
            audio=edit.decode(lambda z: decoder.decode_window(z,self.check,decoded),self.check)
        elif cutting or inserting:
            # One full-context section. Keep the edit's filter and PCM join.
            def decode(z):
                pcm=decoder.decode_window(z,self.check,decoded)
                if edit.filter:
                    from .hissyfilter import apply
                    from .studio import MODELS
                    pcm=apply(pcm.T.copy(),edit.filter,MODELS,device,progress).T
                return pcm
            audio=edit.decode(decode,self.check)
        elif edit:
            def decode(z):
                latent=torch.from_numpy(z.T.copy())[None].to(device)
                samples=decoder.decode(latent,self.check,on_chunk=decoded)[0].cpu().numpy()
                if edit.filter:
                    from .hissyfilter import apply
                    from .studio import MODELS
                    samples=apply(samples,edit.filter,MODELS,device,progress)
                return samples.T
            audio=edit.decode(decode,self.check)
        else:
            audio=decoder.decode(x.float(),self.check,on_chunk=decoded)[0].cpu().numpy()
        log.info('ACE Music · Décodeur · chargement %.2f s · audio %.2f s · %d échantillons par canal',
                 loaded-begin,time.perf_counter()-loaded,audio.shape[-1])
        if not varying and label and cfg.get(kind+'Hissy') is True:
            del decoder,x
            release()
            from .hissyfilter import apply
            from .studio import MODELS
            amount=cfg[kind+'HissyPercent']
            log.info('ACE Music · %s · Hissyfilter · %d %%',label,amount)
            audio=apply(audio,amount/100.,MODELS,device,progress)
        return audio


@torch.inference_mode()
def generate(path,cfg,abc,seed,seconds,prefix,progress,ready,reference=None):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info("ACE Music Flash · %s · %s · %s · seed %d · %d caractères ABC",path.name,device,cfg["mode"],seed,len(abc))
    if device.type=='cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError('Flash nécessite ici un GPU compatible BF16.')
    try:
        with safe_open(str(path),framework='pt',device='cpu') as ck:
            engine=Engine(ck,device,progress)
            if ((cfg.get('flashEdit')=='insert' and cfg.get('mode')=='retake') or
                (origin(cfg)=='cover' and cfg.get('coverMethod')=='ace') or
                (origin(cfg) in ('compose','cover') and reference is not None and reference.get('kind')=='style')):
                engine.checkpoint_path=path
            return engine.run(cfg,abc,seed,seconds,prefix,ready,reference)
    finally:
        release()
