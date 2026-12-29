# Adapted from ACE Music V1 Flash v0.4.1 (abb4b7d), ACE Music contributors.
# Apache-2.0, see LICENSE_ACE.txt. Modified 2026-12-26 for Studio DEV26.
"""Session.new_version / replace / fork / rerender for a file-backed Studio take."""
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
import numpy as np
import yaml

from . import section, song_text
from .edit_language import dit_language
from .rendering import edit_settings
from .timeline import Timeline, SAMPLES_PER_FRAME as S

NAMES={'rewrite':'Réécrire','continue':'Continuer','insert':'Insérer','cut':'Couper','vary':'Variation'}


def _sidecar(src,name):
    path=src.parent/name
    if src.name in ('master.wav','preview.wav') and not path.is_symlink() and path.is_file() and path.stat().st_size<=4_000_000:
        return path.read_text('utf8')
    return ''


def _digest(path):
    with path.open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
        return digest.digest()


def save_latent(src,latent):
    if latent.ndim!=2 or latent.shape[1]!=128 or not np.isfinite(latent).all():
        raise ValueError('Latent Flash invalide.')
    path=src.with_suffix('.latent4')
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            f.write(_digest(src))
            np.asarray(latent,dtype='<f4').tofile(f)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _whole_frames(seconds):
    # Keep truncation between frame boundaries. Decimal times on a boundary
    # can land just below it in binary, e.g. 16.4 * 25 = 409.99999999999994.
    return math.floor(seconds*section.FRAME_RATE+1e-8)


def _insert_length(cfg,key,point):
    if cfg.get('insertUnit')=='bars':
        # The browser resolves an adaptive local measure. A direct graph run
        # can skip the editor's disabled button or load an older workflow.
        timing=cfg.get('insertTiming')
        count=cfg.get('insertBars')
        bar=timing.get('barSeconds') if isinstance(timing,dict) else None
        if (type(count) is not int or not 1<=count<=2**53-1 or
                type(bar) not in (int,float) or not 0<bar<=600 or
                timing.get('src')!=key or timing.get('cut')!=point or timing.get('bars')!=count):
            raise ValueError('Durée en mesures non validée. Ouvre Insérer et attends la grille ou règle le tempo manuellement.')
        # Match flashFrames() and Section.at(), including ties to even.
        length=round(count*bar*section.FRAME_RATE/2)*2/section.FRAME_RATE
        if cfg.get('insertLength')!=length:
            raise ValueError('La durée ne correspond plus aux mesures. Recalcule la grille dans Insérer.')
    else:
        length=float(cfg.get('insertLength',0))
    if not length>0:
        raise ValueError('Indique la durée à insérer.')
    return length


class FlashEdit:
    def __init__(self,src,x,cfg,abc):
        self.pcm=x.T
        self.total=(len(self.pcm)+S-1)//S
        self.src=src
        self.kind=cfg['flashEdit']
        if self.kind not in NAMES:
            raise ValueError('Mode d’édition Flash inconnu.')
        self.codes=None
        self.latent=None
        self.section=None
        self.strength=1.
        self.next_line=None
        self.target=self.total
        self.frame=0
        self.rendered=[]
        self.gain=None
        old=json.loads(_sidecar(src,'settings.json') or '{}')
        manifest=json.loads(_sidecar(src,'take.json') or '{}')
        # Older Variation masters have flashEdit but no explicit gain policy.
        self.gain_only=src.name=='master.wav' and (
            manifest.get('flashEdit')=='vary' or manifest.get('listeningGainOnly') is True)
        codes=json.loads(_sidecar(src,'codes.json') or 'null')
        if src.name=='preview.wav' and isinstance(codes,list):
            codes=codes[:self.total]
        # A re-encoded replacement may have the same length as the previous master.
        if self.valid_codes(codes) and not src.with_suffix('.codes4').exists():
            self.codes=codes
            gain=manifest.get('listeningGain' if src.name=='master.wav' else 'previewGain')
            if isinstance(gain,(float,int)) and math.isfinite(gain) and gain>0:
                self.gain=gain
        path=src.with_suffix('.latent4')
        if not path.is_symlink() and path.is_file() and path.stat().st_size==32+self.total*512:
            with path.open('rb') as f:
                if f.read(32)==_digest(src):
                    cached=np.fromfile(f,'<f4').reshape(-1,128)
                    if np.isfinite(cached).all():
                        self.latent=cached
                else:
                    self.codes=None
                    self.gain=None
        self.source_seed=manifest.get('seed') if src.name=='master.wav' else None
        origin=manifest.get('originMode',manifest.get('mode'))
        self.filter=0
        if self.kind=='vary':
            # Variation owns its switches. Never inherit a filter from the source.
            self.filter=1. if cfg.get('variationHissy') is True else 0.
            cfg['variationHissy']=bool(self.filter)
            # Old workflows used these keys when printing a generated WAV.
            cfg.pop('variationDenoise',None)
            cfg.pop('variationDenoiseDb',None)
        elif origin in ('compose','cover') and old.get(origin+'Hissy') is True:
            self.filter=old.get(origin+'HissyPercent',100)/100
        elif origin=='retake':
            self.filter=float(old.get('editFilter',0))
        cfg.pop('retakeEditor',None)
        self.upload=song_text.is_upload(src)
        self.abc='' if self.upload else _sidecar(src,'score.abc')
        plan='' if self.upload else _sidecar(src,'plan.txt')
        if self.kind!='insert':
            plan=plan.strip()
        meta=yaml.safe_load(plan.strip().removeprefix('<think>').removesuffix('</think>').strip()) or {}
        if not isinstance(meta,dict):
            raise ValueError('Plan Flash incorrect.')
        key=src.parent.name+'/'+src.name
        current=cfg.get('songTextKey')==key
        if self.kind!='vary' and current and type(cfg.get('editHissy')) is bool:
            self.filter=(self.filter or 1.) if cfg['editHissy'] else 0.
        cfg['editFilter']=self.filter
        if self.upload:
            text=song_text.sanitized(dict(caption=cfg.get('editCaption',''),lyrics=cfg.get('importLyrics',''))) if current else song_text.load(src)
            if not current:
                # Direct graph jobs can precede the editor's asynchronous load.
                # Save exactly the source snapshot used, never another file's draft.
                cfg.update(songTextKey=key,editCaption=text['caption'],importLyrics=text['lyrics'],
                           editLyrics=text['lyrics'],editLyricsChanged=False,editNextLine='',editHissy=False)
            caption=text['caption'].strip()
            written=text['lyrics'].strip()
        else:
            caption=str(old.get('prompt') or meta.get('caption') or '').strip()
            written=str(old.get('lyrics') or '').strip()
            if old.get('instrumental') and written and not section.is_instrumental_lyric(written):
                written='[Instrumental]'
        if not caption:
            raise ValueError('Renseigne la description du morceau source avant de lancer l’édition Flash.')
        self.source_caption,self.source_lyrics=caption,written
        lyrics=written
        if self.kind in ('rewrite','continue','insert') and current and cfg.get('editLyricsChanged') is True:
            lyrics=cfg.get('editLyrics','').strip()
        if not meta:
            meta=dict(bpm='N/A',caption=caption,duration=round(self.total/25),keyscale='N/A',
                      language=dit_language(None,written),timesignature='N/A')
            plan=''
        if self.kind=='insert':
            from .insert_context import (inherit_lm_settings,inherit_render_settings,validate_insert_options,
                                         resolve_caption,replace_caption)
            if not self.upload and old:
                inherit_lm_settings(cfg,old)
                inherit_render_settings(cfg,old)
                # A later ABC transcription does not belong to the saved
                # generation prompt. The insertion checkpoint, when present,
                # retains the actual original prefix independently of this file.
                if old.get('autoABC') is False and 'abc' in old and not old.get('abc'):
                    self.abc=''
            validate_insert_options(cfg)
            # Session.describe_again: retain the song's CoT when only lyrics
            # change. The DiT language is a separate condition, not a plan edit.
            if not plan.strip() or '<think>' not in plan or '</think>' not in plan:
                plan='<think>\n'+yaml.safe_dump(meta,sort_keys=False,allow_unicode=True)+'</think>'
            lm_settings=dict(old)
            if self.upload:
                for name in ('plan_caption_prompt','planCaptionPrompt','plan_caption','caption'):
                    if name in cfg:
                        lm_settings[name]=cfg[name]
            self.insert_origin=dict(settings=lm_settings,plan=plan,abc=self.abc,
                                    native=not self.upload and self.codes is not None,
                                    saved=_sidecar(src,'master.insertlm') if src.name=='master.wav' else '')
            if not self.insert_origin['native']:
                self.abc=''
            # Snapshot of the unmodified source is kept above: audio encoding
            # and the saved IDs still use it. Only the new version is described.
            self.insert_caption=resolve_caption(cfg,current,caption,lyrics)
            self.insert_instrumental=bool(current and cfg.get('insertInstrumental') is True)
            self.insert_instrumental_description=cfg['insertCaption']
            cfg['insertInstrumental']=self.insert_instrumental
            if self.insert_caption!=caption:
                caption=self.insert_caption
                plan=replace_caption(plan,caption)
                meta['caption']=caption
                self.abc=''
        if written!=lyrics:
            self.abc=''
            if self.kind!='insert':
                plan=''
        language=dit_language(meta.get('language'),lyrics)
        if language!=meta.get('language'):
            meta['language']=language
            if self.kind!='insert':
                plan=''
        if self.kind=='continue':
            point=float(cfg.get('cut',0))
            if not 0<=point<=len(self.pcm)/48000:
                raise ValueError('Place le point de reprise dans le morceau.')
            self.frame=_whole_frames(point)//2*2
            duration=float(cfg.get('editDuration',0))
            if not duration and src.name=='preview.wav' and manifest.get('pending'):
                duration=float(old.get('targetSeconds',0))
                self.target=_whole_frames(duration) if duration>self.total/25 else 15000
                duration=0
            if not 0<=duration<=600:
                raise ValueError('La durée totale doit rester entre 0 et 600 s.')
            if duration and _whole_frames(duration)!=self.total:
                if self.abc:
                    raise ValueError('Continuer avec une partition impose la durée d’origine. Mets la durée à 0.')
                self.target=_whole_frames(duration)
                meta['duration']=self.target/25
                plan=''
            if self.target<=self.frame or self.target<2:
                raise ValueError('La durée totale doit dépasser le point de reprise.')
            cfg['cut']=self.frame/25
        elif self.kind=='vary':
            self.strength=float(cfg.get('editStrength',100))/100
            if not 0<self.strength<=1:
                raise ValueError('La force doit être supérieure à 0 et au plus égale à 100 %.')
        else:
            if self.kind=='insert':
                start=end=float(cfg.get('cut',0))
                length=_insert_length(cfg,key,start)
            else:
                start=float(cfg.get('start',0))
                end=float(cfg.get('end',0)) or self.total/25
                length=0 if self.kind=='cut' else (float(cfg.get('editLength',0)) or None)
                if start>=end:
                    raise ValueError('Sélectionne un passage.')
            s=self.section=section.Section.at(start,end,length,self.total,15000)
            if self.kind!='insert' and s.end<=s.start:
                raise ValueError('La sélection est trop courte.')
            if self.kind!='cut' and not s.frames:
                raise ValueError('Le nouveau passage doit durer au moins 80 ms.')
            self.target=s.start+s.frames+self.total-s.end
            self.frame=s.start
            if s.frames:
                given=cfg.get('editNextLine') if current else None
                if given is None or given=='':
                    self.next_line=1 if section.is_instrumental_lyric(lyrics) else section.line_after_edit(written,lyrics)
                else:
                    value=float(given)
                    if not value.is_integer() or not 0<=value<=len(lyrics.splitlines())+1:
                        raise ValueError('Vérifie le numéro de ligne qui suit le passage.')
                    self.next_line=int(value)
        self.seconds=self.target/25
        if not plan:
            plan='<think>\n'+yaml.safe_dump(meta,sort_keys=False,allow_unicode=True,width=100000)+'</think>'
        self.plan=plan
        self.meta=meta
        cfg.update(plan=plan,prompt=caption,lyrics=lyrics,instrumental=section.is_instrumental_lyric(lyrics),
                   autoABC=bool(self.abc.strip()),stems=False)
        self.method,self.steps=edit_settings(cfg)

    def output_plan(self,seconds):
        # The LM uses the source plan. Publish the exact rendered WAV length
        # separately so repeated edits never reuse the original duration.
        if self.kind=='insert':
            from .composer import replace_cot_field
            # The displayed duration must round-trip to the physical WAV
            # length, including any fractional sample frame from the source.
            return replace_cot_field(self.plan,'duration',repr(float(seconds)))
        fields=dict(self.meta,duration=seconds)
        return '<think>\n'+yaml.safe_dump(fields,sort_keys=False,allow_unicode=True,width=100000)+'</think>'

    def same_samples(self,output):
        # Compare actual listening PCM after export, bounded even for 10-minute stereo WAVs.
        return (output.T.shape==self.pcm.shape and
                all(np.array_equal(output[:,i:i+48000].T,self.pcm[i:i+48000])
                    for i in range(0,len(self.pcm),48000)))

    def valid_codes(self,seq):
        return isinstance(seq,list) and len(seq)==self.total and all(type(i) is int and 0<=i<32768 for i in seq)

    def prepare_audio(self,root,progress,model):
        progress('Édition Flash · '+NAMES[self.kind])
        self.tokenizer_checkpoint=None
        if self.codes is None:
            # HoppouAI uses the BF16 base LM for audio, independently of the renderer.
            if 'int8' in model.name.lower():
                from . import model_library as library,provision
                installed=library.flash(library.index())
                model=provision.flash(root,installed,'bf16',progress)
                self.tokenizer_checkpoint=model
            stat=model.stat()
            # The audio tokenizer listens with the original caption and lyrics,
            # never with the new version's draft. Use the same trimmed snapshot
            # as tokenize(), even if the user edits another field while queued.
            audio_key=[_digest(self.src).hex(),model.name,stat.st_size,stat.st_mtime_ns]
            text_key=[hashlib.sha256(value.encode('utf-8')).hexdigest()
                      for value in (self.source_caption,self.source_lyrics)]
            self.signature=[*audio_key,'ms2-v2',*text_key]
            self.cache=self.src.with_suffix('.codes4')
            if self.latent is not None and not self.cache.is_symlink() and self.cache.is_file() and self.cache.stat().st_size<200000:
                try:
                    record=json.loads(self.cache.read_text('ascii'))
                except (ValueError,OSError):
                    record=None
                previous=record.get('signature') if isinstance(record,dict) else None
                if previous==self.signature and self.valid_codes(record.get('codes')):
                    self.codes=record['codes']
                    progress('Édition · encodage en cache')
                elif isinstance(previous,list) and previous[:4]==audio_key:
                    if previous[4:5]==['ms2-v1']:
                        progress('Édition · ancien cache sans empreinte du texte · nouvelle analyse')
                    elif len(previous)==7 and previous[4]=='ms2-v2' and previous[5:]!=text_key:
                        if previous[5]==text_key[0]:
                            reason='paroles d’origine modifiées'
                        elif previous[6]==text_key[1]:
                            reason='description modifiée'
                        else:
                            reason='description et paroles d’origine modifiées'
                        progress('Édition · '+reason+' · nouvelle analyse')
        if self.latent is None or self.codes is None:
            from .ms2 import encode_source
            if self.codes is None:
                progress('Édition · modèle de lecture · '+model.name)
            original,self.token_latents,self.paths=encode_source(
                np.ascontiguousarray(self.pcm.T),root,model,progress,codes=self.codes is None)
            self.latent=original.numpy()
            if self.codes is not None:
                save_latent(self.src,self.latent)

    def tokenize(self,engine):
        from .influence import listen
        ref=dict(latents=self.token_latents,paths=self.paths,label='Édition',
                 caption=self.source_caption,lyrics=self.source_lyrics,edit=True)
        del self.token_latents
        self.codes=listen(engine.lm,engine.tok.lm,ref,engine.execution_device,engine.dtype,engine.progress)
        if not self.valid_codes(self.codes):
            raise ValueError('Les codes et le WAV ont des durées différentes.')
        save_latent(self.src,self.latent)
        tmp=None
        try:
            with tempfile.NamedTemporaryFile('w',dir=self.src.parent,delete=False,encoding='ascii') as f:
                tmp=Path(f.name)
                json.dump(dict(signature=self.signature,codes=self.codes),f)
            tmp.replace(self.cache)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def music(self,engine,tok,seed):
        if self.kind=='insert':
            from .insert_context import music
            return music(self,engine,tok,seed)
        s=self.section
        if self.kind=='vary':
            return self.codes[:]
        head=self.codes[:self.frame]
        tail=self.codes[s.end:] if s else []
        if self.kind=='cut':
            return head+tail
        wanted=s.frames if s else self.target-self.frame
        context=tok['chat']+self.plan+('\n<abc>\n'+self.abc+'</abc>' if self.abc else '')+'\n\n'
        before=head
        if self.next_line and tail:
            around=section.lyrics_around_section(tok['lyrics'],self.next_line)
            chat=engine.tok.tokenize_with_weights(tok['caption'],lyrics=around,use_abc=False)['chat']
            length=float(self.meta.get('duration') or self.seconds)
            longer=max(length,min(round(length*1.5),600))
            context=chat+re.sub(r'(?m)^duration:.*$',f'duration: {longer:.15g}',self.plan)+'\n\n'
            before=tail+head
        fresh=[]
        for attempt in range(6):
            engine.prefix=before+fresh
            fresh+=engine._run_stage(tok,context,'music',len(before)+wanted,seed+1+attempt)
            if len(fresh)==wanted or (not s and fresh):
                return head+fresh+tail
            if not s:
                raise ValueError('Flash a terminé au point de reprise. Essaie une autre seed.')
            fresh=fresh[:max(0,len(fresh)-50*(attempt+1))]
        raise ValueError('Flash termine le morceau dans la sélection. Essaie une autre seed ou une sélection plus courte.')

    def edge(self):
        s=self.section
        self.output_latent=np.concatenate([self.latent[:s.start],self.latent[s.end:]])
        kept=self.pcm[:s.start*S] if s.start else self.pcm[s.end*S:]
        return section.soften(kept,start=not s.start).T

    def branch(self):
        if self.kind=='vary':
            # Session.rerender starts a new timeline. A fork at zero would
            # crossfade the old WAV into the first window, even at 100%.
            return Timeline(fixed_window=True)
        original=Timeline()
        original.latent=self.latent
        original.committed=len(self.pcm)
        return original.fork(self.frame,self.pcm)

    def diffuse(self,codes,render):
        # Same Timeline windows, queued for one decoder load after freeing the DiT.
        self.rendered=[]
        z=self.latent
        s=self.section
        if s:
            self.files=s.files(z,self.pcm)
            self.spec=dict(start=s.start,frames=s.frames,before=s.before,after=s.after)
            w=section.render_plan(self.spec,z,self.files['latent'])
            self.begin=w['begin']
            latent=render(codes[self.begin:w['end']],reference=w['reference'],tail=w['tail'],
                          redo=s.before,tail_redo=s.after)
            self.output_latent=np.concatenate([z[:self.begin],latent,z[s.end+len(w['tail']):]])
            self.rendered.append((None,latent))
        else:
            tl=self.branch()
            while (w:=tl.next_window(len(codes),True)) is not None:
                # Pipeline.variation uses the original latent for the seed
                # mixture, and the newly rendered overlap for continuity.
                variation={}
                if self.kind=='vary' and self.strength<1:
                    variation=dict(base=z[w.start:w.end],strength=self.strength)
                latent=render(codes[w.start:w.end],reference=tl.reference(w),tail=z[:0],
                              redo=w.redo,streaming=True,**variation)
                self.rendered.append((w,latent))
                tl.latent=np.concatenate([tl.latent[:w.start],latent])
                tl.retake=False
            self.output_latent=tl.latent

    def decode(self,decode,check):
        def window(z):
            pcm=decode(z)
            if self.gain is None or self.kind=='vary':
                return pcm
            # Studio stores listening WAVs. Apply their gain only to newly decoded audio.
            if self.gain_only:
                return pcm*np.float32(self.gain)
            from .sheet_audio import processed_range,BLOCK
            out=np.empty_like(pcm)
            for i in range(0,len(pcm),BLOCK):
                check()
                stop=min(i+BLOCK,len(pcm))
                out[i:stop]=processed_range(pcm,i,stop,self.gain)
            return out
        if self.kind in ('continue','vary'):
            tl=self.branch()
            parts=[self.pcm[:tl.committed]]
            for w,z in self.rendered:
                parts.append(tl.accept(w,z,window(z),codec_tail=0)[1])
            parts.append(tl.finish()[1])
            audio=np.concatenate(parts)
            if self.kind=='vary':
                # A WAV need not end on a 1/25 s token boundary.
                audio=audio[:len(self.pcm)]
        else:
            audio=window(self.rendered[0][1])
            s=self.section
            if s:
                mid=section.join(self.spec,audio,self.begin,self.files)
                audio=np.concatenate([self.pcm[:(s.start-s.before)*S],mid,self.files['rest']])
                # An insertion adds whole 80 ms pairs, even when the last
                # source frame was partial. Discard its decoder padding at EOF.
                if s.end<self.total or self.kind=='insert':
                    audio=audio[:len(self.pcm)+(s.frames-s.end+s.start)*S]
            else:
                audio=audio[:len(self.pcm)]
        self.rendered=[]
        return np.ascontiguousarray(audio.T)
