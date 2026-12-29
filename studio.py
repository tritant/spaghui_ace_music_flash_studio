from functools import lru_cache
import hashlib
import json
import math
from studio_log import log
import os
from pathlib import Path
import re
import shutil
from secrets import randbits
import tempfile
import time
from threading import RLock
from uuid import uuid4

from app_paths import PROJECT_ROOT
from node_extensions import Routes,web
from sound_values import Audio,MAX_SAMPLES

from . import provision, model_library as library
from .progress import StudioProgress
from .rendering import LABELS,origin as _origin,render_settings,edit_settings
from .score_validation import _flash_score, _require_flash_score, ScoreError

ROOT=PROJECT_ROOT/'data'/'outputs'/'Ace_music_flash_studio'
MODELS=PROJECT_ROOT/'models'/'ace_music'
ROUTES=Routes()
API='/ace-flash-v1/{project}'
STATUS={}
_BUSY={}
_ACTIVE_SEEDS={}
_EDIT=RLock()
_SESSION=uuid4().hex
_QUEUED=None  # Temporary per-process index. Access only while holding _EDIT.


def _claim_command(token):
    # Evicting old IDs would allow undo or a restored graph to replay an action.
    # A private temporary SQLite database bounds the page cache and disappears
    # when the session closes. No project files or persistent database.
    global _QUEUED
    if _QUEUED is None:
        import sqlite3
        db=sqlite3.connect('',isolation_level=None,check_same_thread=False)
        db.execute('PRAGMA cache_size=-256')
        db.execute('CREATE TABLE seen (id BLOB PRIMARY KEY) WITHOUT ROWID')
        _QUEUED=db
    return _QUEUED.execute('INSERT OR IGNORE INTO seen VALUES (?)',(bytes.fromhex(token),)).rowcount==1

_RUN_STATES={}


def _record_run(pid,token,phase,message=''):
    # Independent of the project-wide status (other jobs may be running).
    if not isinstance(token,str) or not re.fullmatch('[a-f0-9]{32}',token):
        return
    with _EDIT:
        key=(pid,token)
        _RUN_STATES.pop(key,None)
        _RUN_STATES[key]=dict(phase=phase,message=message[:500])
        if len(_RUN_STATES)>256:
            del _RUN_STATES[next(iter(_RUN_STATES))]


def prepare_queue(params):
    # The host may merge queuedParams after the user has edited the card.
    # Return only the transient command, never any of the editable fields.
    raw=params.get('command')
    if not raw:
        return {}
    event=json.loads(raw)
    token=event.get('id') if isinstance(event,dict) else None
    if isinstance(token,str) and re.fullmatch('[a-f0-9]{32}',token):
        with _EDIT:
            if event.get('session')==_SESSION and _claim_command(token):
                return {}
    # Replay, undo or a restored workflow from another server session.
    return {'command':''}


def _check_session(event):
    if event.get('session')!=_SESSION:
        raise ValueError('Session du Studio expirée. Actualise le Studio, puis relance l’action demandée.')


def _launch(cfg,command):
    cfg.pop('_once',None)  # Legacy launch snapshots are never project settings.
    if not command:
        return
    event=json.loads(command)
    if not isinstance(event,dict):
        raise ValueError('Commande du Studio incorrecte.')
    _check_session(event)
    changes=event.get('changes')
    if not isinstance(changes,dict) or set(changes)-{
        'resumeId','mode','retakeMaster','retakeEditor','actionSource','partitionMaster','editorRequest','composeRequest','resultRequest',
        'batch','seedMode','variations','spinId','editAsr'}:
        raise ValueError('Commande du Studio incorrecte.')
    cfg.update(changes)
    return event.get('id')


def project(pid):
    if not isinstance(pid,str) or not re.fullmatch('[a-f0-9]{32}',pid):
        raise ValueError('Projet non valide. Crée un projet dans l’onglet Historique.')
    return ROOT/pid


def asset(base,key):
    if not isinstance(key,str) or not re.fullmatch(r'[a-f0-9]{32}/[a-z0-9_-]{1,36}\.(wav|abc|mid|txt|json|png)',key):
        raise ValueError('Sélectionne un fichier dans l’historique du projet.')
    file=(base/key).resolve()
    if not file.is_relative_to(base.resolve()) or not file.is_file():
        raise ValueError('Fichier absent de ce projet.')
    return file


def source(base,key):
    path=asset(base,key)
    if path.suffix!='.wav':
        raise ValueError('Sélectionne un fichier audio.')
    return path


def write_json(path,value):
    temp=path.with_suffix('.tmp')
    try:
        temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf8')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def tools(files):
    result={}
    for path in (MODELS/'audio.cpp').glob('*.json'):
        try:
            config,_=provision.local_tool(MODELS,path.stem,{'sep','midi','asr','svc','svs'})
            result.setdefault(config['kind'],[]).append(path.stem)
        except (ValueError,KeyError,OSError,TypeError,RuntimeError,AttributeError):
            continue
    for key,item in provision.CATALOG['tools'].items():
        kind=item['recipe']['kind']
        if key in result.get(kind,()):
            continue
        required=[item]+([item['aligner']] if 'aligner' in item else [])
        if all(next(library.candidates(provision.filename(spec),files,spec['size']),None)
               for spec in required):
            result.setdefault(kind,[]).append(key)
    return result


class Take:
    def __init__(self,base,title,mode,parent='',*,staged=False):
        self.destination=base/uuid4().hex
        self.path=base/'.work'/self.destination.name if staged else self.destination
        with _EDIT:
            if staged:
                _local(base/'.work')
            self.path.mkdir(parents=True)
        self.data=dict(id=self.path.name,title=str(title)[:100],mode=mode,parent=parent,time=time.time(),
                       files=[],seconds=0)

    def discard_pending(self):
        if self.path!=self.destination:
            shutil.rmtree(self.path,ignore_errors=True)
            with _EDIT:
                try:
                    self.path.parent.rmdir()
                except OSError:
                    pass  # Another job still owns a staged take.

    def publish(self):
        self.data['files']=sorted(x.name for x in self.path.iterdir() if x.suffix in
                                   ('.abc','.wav','.mid','.txt','.json','.png') and x.stem not in ('take','codes'))
        with _EDIT:
            write_json(self.path/'take.json',self.data)
            if self.path!=self.destination:
                self.path.rename(self.destination)
                self.path=self.destination
                try:
                    self.path.parent.joinpath('.work').rmdir()
                except OSError:
                    pass
        return self.data

    def audio(self,x,name='master',*,listen=None):
        from .audio import write,stereo,RATE
        target=self.path/(name+'.wav')
        tmp=self.path/('.'+name+'.tmp')
        try:
            if listen is None:
                write(tmp,x)
            else:
                from .sheet_audio import write_listening
                gain=write_listening(stereo(x,RATE).T,tmp,listen)
                self.data['listeningGain' if name=='master' else 'previewGain']=float(gain)
                listen()
                label=LABELS.get(self.data.get('originMode',self.data['mode']),'Studio')
                log.info('ACE Music · %s · WAV 24 bits · limiteur doux ×4 · cible -16 LUFS · gain %+.2f dB',
                         label,20*math.log10(gain))
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        self.data['seconds']=x.shape[1]/RATE

    def text(self,name,value):
        if value:
            if name.endswith('.abc'):
                from .cover import score_lf
                # Windows text mode otherwise reintroduces CRLF on disk.
                (self.path/name).write_bytes(score_lf(value).encode('utf8'))
            else:
                (self.path/name).write_text(value,encoding='utf8')


@ROUTES.get(API+'/loras')
def lora_list(req):
    # Scan shared model paths on demand only, never on the periodic take poll.
    from model_paths import list_models
    return web.json_response(dict(loras=list_models('loras')))


def _style_mode(kind, ref):
    # Cover owns the root fields, where "mode" is the operation itself.
    return ((kind=='cover' and ref.get('coverInfluenceMode')=='style') or
            (kind=='compose' and ref.get('mode')=='style'))


@lru_cache(maxsize=256)
def _saved_inputs(path,stamp):
    # Old manifests lack the original operation. Cache only the small subset
    # needed by the poller, never the lyrics or the score.
    cfg=_studio_settings(path.read_text('utf8'))
    kind=_origin(cfg)
    src=cfg.get('src') or ''
    ref=cfg if kind=='cover' else (cfg.get('composeInfluence') or {}) if kind=='compose' else {}
    # A Style take owns a frozen clip. Even a partial LM resume needs no source WAV.
    if _style_mode(kind,ref):
        ref={}
    key=ref.get('influenceSrc') if ref.get('influence') else None
    needs_score=bool(cfg.get('abc') or kind=='cover' or
                     (kind=='compose' and (cfg.get('composeScore') in ('auto','abc') or cfg.get('autoABC'))))
    valid=(type(cfg.get('seed')) is int and 0<=cfg['seed']<2**53 and
           all(isinstance(cfg.get(k),str) for k in ('prompt','lyrics')) and
           (not ref.get('influence') or isinstance(key,str) and bool(key)))
    if not isinstance(src,str) or not isinstance(key,(str,type(None))):
        raise ValueError('Référence incorrecte.')
    return kind,src,src if key=='@source' else key,float(cfg.get('targetSeconds',30)),needs_score,valid


def _codes_ready(info,seconds,count):
    from .cover import code_count
    if info.get('coverMethod')=='ace':
        return bool(info.get('lmComplete') or (seconds>0 and count>=math.floor(seconds*25)))
    return bool(info.get('lmComplete') or (seconds>0 and count>=code_count(seconds)))


def _stamp(path):
    st=path.stat()
    return st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_ino


def _read_resume(folder,needs_score):
    import yaml
    prefix=json.loads((folder/'codes.json').read_text('utf8'))
    if (not isinstance(prefix,list) or not 1<=len(prefix)<=15000 or
            any(type(n) is not int or not 0<=n<32768 for n in prefix)):
        raise ValueError('codes invalides')
    plan=(folder/'plan.txt').read_text('utf8')
    try:
        fields=yaml.safe_load(plan.strip().removeprefix('<think>').removesuffix('</think>').strip())
    except yaml.YAMLError as exc:
        raise ValueError('plan invalide') from exc
    if not isinstance(fields,dict) or not fields:
        raise ValueError('plan invalide')
    score=folder/'score.abc'
    abc=score.read_text('utf8') if needs_score or score.exists() else ''
    if needs_score or abc:
        _require_flash_score(abc)
    return prefix,plan,abc


@lru_cache(maxsize=256)
def _checked_count(folder,needs_score,stamps):
    # Keep only the count between polls, not the score or the token stream.
    return len(_read_resume(folder,needs_score)[0])


def _take_info(path):
    item=json.loads(path.read_text('utf8'))
    if (not isinstance(item,dict) or item.get('id')!=path.parent.name or
            not isinstance(item.get('files'),list) or not all(isinstance(v,str) for v in item['files']) or
            not isinstance(item.get('mode'),str) or not isinstance(item.get('title'),str) or
            not isinstance(item.get('parent',''),str) or
            not all(type(item.get(k)) in (int,float) and math.isfinite(item[k]) for k in ('time','seconds'))):
        raise ValueError('Historique incohérent.')
    item.pop('requiredAudio',None)
    item.pop('resumeIssue',None)
    if not item.get('pending') and (item.get('mode')!='resume' or item.get('originMode')):
        return item
    # The manifest survives even if the settings file cannot be read.
    # Do not let a damaged retake lose its last link to the original.
    if item.get('pending') and item.get('parent') and (
            item['mode']=='retake' or item.get('originMode')=='retake'):
        item['requiredAudio']={'master original':item['parent']}
    try:
        settings=path.with_name('settings.json')
        kind,src,ref,seconds,needs_score,valid=_saved_inputs(settings,_stamp(settings))
        item['originMode']=kind
        if not item.get('pending'):
            return item
        # Keep dependencies even if the remaining files need to be restored.
        deps=item.setdefault('requiredAudio',{})
        if kind=='retake':
            deps['master original']=src or item.get('parent','')
            if not src:
                valid=False
        if ref:
            deps['référence B']=ref
        folder=path.parent
        if kind in ('cover','compose') and item.get('stylePlacement'):
            clip=folder/'reference-style.npz'
            if clip.is_symlink() or not clip.is_file():
                item['resumeIssue']='Reprise impossible · extrait Style manquant.'
                return item
        needs_score=needs_score or 'score.abc' in item['files']
        files=[folder/'codes.json',folder/'plan.txt']
        if needs_score and not (folder/'score.abc').is_file():
            raise ScoreError('Partition Flash absente.')
        if needs_score or (folder/'score.abc').exists():
            files.append(folder/'score.abc')
        count=_checked_count(folder,needs_score,tuple(map(_stamp,files)))
        if 'generated' in item and round(float(item['generated'])*25)!=count:
            raise ValueError('codes incomplets')
        if not valid or kind not in ('cover','compose','retake') or not (seconds==-1 or .04<=seconds<=600):
            raise ValueError('paramètres de reprise incorrects')
        if ref and _codes_ready(item,seconds,count):
            deps.pop('référence B')
        for role,key in deps.items():
            try:
                source(path.parent.parent,key)
            except ValueError:
                item['resumeIssue']='Reprise impossible · '+role+' introuvable.'
                break
    except ScoreError as exc:
        item['resumeIssue']='Reprise impossible · '+str(exc)
    except (OSError,ValueError,TypeError,AttributeError,OverflowError,RecursionError):
        if item.get('pending'):
            item['resumeIssue']='Reprise impossible · sauvegarde incomplète.'
    return item


def _inventory(base,skipped=None):
    for path in base.glob('*/take.json'):
        if not re.fullmatch('[0-9a-f]{32}',path.parent.name):
            continue
        try:
            if not path.is_symlink() and path.resolve().is_relative_to(base.resolve()):
                yield _take_info(path)
        except (OSError,ValueError,TypeError,OverflowError,RecursionError):
            # Leave damaged folders alone. A hidden take can still depend
            # on a master or reference, so retain recoverable dependency hints.
            if skipped is not None:
                skipped.append(path.parent.name)
            elif (path.parent/'codes.json').exists():
                try:
                    settings=path.with_name('settings.json')
                    kind,src,ref,_,_,_=_saved_inputs(settings,_stamp(settings))
                except (OSError,ValueError,TypeError,AttributeError,OverflowError,RecursionError):
                    continue
                deps={'master original':src} if kind=='retake' and src else {}
                if ref:
                    deps['référence B']=ref
                yield dict(id=path.parent.name,title='Historique endommagé',requiredAudio=deps)


@ROUTES.get(API+'/list')
def listing(req):
    from . import VERSION
    base=project(req.match_info['project'])
    takes=[]
    with _EDIT:
        active_seed=_ACTIVE_SEEDS.get(base.name)
        launch=_RUN_STATES.get((base.name,req.query.get('launch')))
        skipped=[]
        cleanup=_recover_deletions(base) if not _BUSY.get(base.name) else []
        takes=list(_inventory(base,skipped))
        # A forced shutdown may leave a published WAV awaiting its MIDI.
        if not _BUSY.get(base.name):
            for item in takes:
                if item.get('autoMidi')=='running':
                    item['autoMidi']='stopped'
    files=library.index(refresh=req.query.get('scan')=='1')
    installed=library.flash(files)
    shared=[k for k,p in installed.items() if not p.is_relative_to(PROJECT_ROOT/'models')]
    return web.json_response(dict(session=_SESSION,version=VERSION,launch=launch,cleanup=cleanup,skipped=skipped,takes=sorted(takes,key=lambda t:t['time'],reverse=True),
        tools=tools(files),models=sorted(installed),shared=shared,
        demucs=(MODELS/provision.HD).is_file() or bool(next(library.candidates(provision.HD,files),None)),
        available={k:dict(kind=v['recipe']['kind'],license=v['recipe'].get('license',''),
                         size=v['size']+v.get('aligner',{}).get('size',0))
                   for k,v in provision.CATALOG['tools'].items()},
        flash={k:provision.filename(v) for k,v in provision.FLASH.items()},
        sheet=provision.sheet_ready(MODELS,files),
        activeSeed=active_seed,status=STATUS.get(base.name,''),ffmpeg=bool(shutil.which('ffmpeg') or (MODELS/'.runtime'/'exports'/'ffmpeg.ready').exists())))


_STEM=re.compile(r's_[a-z0-9_-]{1,34}\.wav')


def _local(path):
    if path.is_symlink() or getattr(path,'is_junction',lambda:False)() or path.resolve()!=path.parent.resolve()/path.name:
        raise ValueError('Suppression refusée sur un lien.')


class _ResumeConflict(ValueError):
    def __init__(self,items):
        self.items=items
        super().__init__('Suppression suspendue. Des reprises utilisent ces fichiers.')


class _UnlistedStems(ValueError):
    def __init__(self,names):
        self.names=names
        super().__init__('Pistes séparées absentes de l’historique. Suppression annulée.')


class _LinkedFiles(ValueError):
    def __init__(self,items):
        self.items=items
        super().__init__('Les éléments rattachés doivent être confirmés.')


def _attachments(base,groups):
    # A saved render, mix or edit owns its master. Its input is provenance,
    # not ownership. A score made from a prompt also stands on its own.
    children={}
    for item in _inventory(base):
        if 'master.wav' in item.get('files',[]) or 'files' not in item:
            continue
        parents=set()
        if item['mode'] in ('midi','partition','transcribe','asr','separate'):
            parents.add(item.get('parent',''))
        if item.get('pending'):
            parents.update(item.get('requiredAudio',{}).values())
        for parent in parents:
            children.setdefault(parent,[]).append(item)
    queue=[tid+'/'+n for tid,names in groups.items() for n in names if n.endswith('.wav')]
    seen=set(groups)
    attached=[]
    while queue:
        for item in children.get(queue.pop(),()):
            tid=item['id']
            if tid in seen:
                continue
            seen.add(tid)
            attached.append(dict(id=tid,mode=item['mode'],title=item['title'],files=sorted(item['files']),
                                 pending=bool(item.get('pending')),parent=item.get('parent','')))
            queue.extend(tid+'/'+n for n in item['files'] if n.endswith('.wav'))
    return sorted(attached,key=lambda t:t['id'])


def _split_extras(base,groups):
    """Annexes owned by a standalone split when its last WAV goes away."""
    result={}
    for tid,selected in groups.items():
        if not re.fullmatch('[a-f0-9]{32}',tid):
            raise ValueError('Génération incorrecte.')
        meta=base/tid/'take.json'
        _local(meta.parent)
        _local(meta)
        item=_take_info(meta)
        files=item['files']
        waves={n for n in files if n.endswith('.wav')}
        if item['mode']=='separate' and waves and waves==set(selected) and all(_STEM.fullmatch(n) for n in waves):
            extras=sorted(set(files)-waves)
            if extras:
                result[tid]=extras
    return result


def _discard_stage(stage,transaction):
    # Only ever unlink files on the journal's allowlist. Keep the journal
    # until the very last backup has gone, including after a partial failure.
    for i in range(len(transaction['paths'])):
        (stage/str(i)).unlink(missing_ok=True)
    for i in range(len(transaction['updates'])):
        (stage/f'new{i}').unlink(missing_ok=True)
    (stage/'transaction.tmp').unlink(missing_ok=True)
    (stage/'transaction.json').unlink(missing_ok=True)
    stage.rmdir()


def _restore_stage(base,stage,transaction):
    # Restore the index last. A retry skips files already moved back.
    for i,key in enumerate(transaction['paths']):
        backup=stage/str(i)
        if not backup.exists():
            continue
        target=base/key
        _local(backup)
        _local(target.parent)
        _local(target)
        if target.exists():
            expected=transaction['updates'].get(key)
            if target.name!='take.json' or not expected or hashlib.sha256(target.read_bytes()).hexdigest()!=expected:
                raise ValueError('Fichier modifié pendant la restauration.')
        backup.replace(target)
    _discard_stage(stage,transaction)


def _recover_deletions(base):
    """Called under _EDIT. Only resume a transaction created by this pack."""
    pending=[]
    for stage in base.glob('.delete-*'):
        try:
            _local(ROOT)
            _local(base)
            _local(stage)
            journal=stage/'transaction.json'
            _local(journal)
            if not journal.exists() and not any(stage.iterdir()):
                # The last unlink may have succeeded before rmdir was blocked.
                stage.rmdir()
                continue
            tx=json.loads(journal.read_text('utf8'))
            if (tx['version']!=1 or tx['project']!=base.name or tx['folder']!=stage.name or
                tx['phase'] not in ('moving','committed') or not isinstance(tx['paths'],list)
                or not isinstance(tx['updates'],dict) or not all(
                    re.fullmatch(r'[0-9a-f]{32}/[a-zA-Z0-9_.-]+',k) and k.split('/')[1] not in ('.','..')
                    for k in tx['paths'])):
                raise ValueError('Journal de suppression inconnu.')
            if tx['phase']=='moving':
                _restore_stage(base,stage,tx)
            else:
                _discard_stage(stage,tx)
                # A crash can also interrupt the removal of empty take folders.
                for key in tx['paths']:
                    if key.endswith('/take.json') and key not in tx['updates']:
                        folder=(base/key).parent
                        _local(folder)
                        try:
                            folder.rmdir()
                        except OSError:
                            pass  # Leave every nonempty folder untouched.
        except (OSError,ValueError,TypeError,KeyError,RecursionError):
            pending.append(stage.name)
    return pending


def _remove(base,body):
    """Only take IDs and published stem filenames are accepted from the UI."""
    _local(ROOT)
    _local(base)
    if _BUSY.get(base.name):
        raise ValueError('Attends la fin du traitement avant de supprimer des fichiers.')
    if not isinstance(body,dict) or body.get('action') not in ('take','stems'):
        raise ValueError('Action de suppression inconnue.')
    groups=body.get('groups')
    whole=body['action']=='take'
    if not isinstance(groups,dict) or not groups or len(groups)>(1 if whole else 512):
        raise ValueError('Sélection incorrecte.')
    if not all(isinstance(names,list) and all(isinstance(n,str) for n in names) for names in groups.values()):
        raise ValueError('Liste de fichiers incorrecte.')
    annexes={} if whole else _split_extras(base,groups)
    if body.get('confirmExtras',{})!=annexes:
        raise ValueError('Les fichiers de séparation ont changé. Actualise l’historique.')
    attached=[] if 'recover' in body else _attachments(base,groups)
    if body.get('confirmLinked',[])!=attached:
        raise _LinkedFiles(attached)
    extras={t['id']:t for t in attached}
    groups={**groups,**{tid:t['files'] for tid,t in extras.items()}}
    targets=[]
    updates=[]
    empty=[]
    for tid,names in groups.items():
        if not re.fullmatch('[a-f0-9]{32}',str(tid)) or not isinstance(names,list):
            raise ValueError('Génération incorrecte.')
        folder=base/tid
        meta=folder/'take.json'
        _local(folder)
        _local(meta)
        data=json.loads(meta.read_text('utf8'))
        if data.get('id')!=tid or not isinstance(data.get('files'),list):
            raise ValueError('Historique incohérent.')
        files=data['files']
        entire=whole or tid in extras
        if entire:
            expected=extras.get(tid,body)
            if sorted(files)!=sorted(names) or expected.get('pending')!=bool(data.get('pending')):
                raise ValueError('Cette génération a changé. Actualise l’historique.')
            removed=set(files)
        else:
            if not names or not all(isinstance(n,str) and _STEM.fullmatch(n) and n in files for n in names):
                raise ValueError('Piste de séparation absente ou incorrecte.')
            removed=set(names)|set(annexes.get(tid,()))
            if data.get('mode')=='separate' and not set(files)-removed:
                entire=True
        keep=[n for n in files if n not in removed]
        unlisted=[]
        for path in folder.iterdir():
            if path==meta:
                continue
            cache=re.fullmatch(r'([a-z0-9_-]+)\.(?:(?:full|melody)\.(?:abc|sheet)|refined(?:_beats(?:_melody)?)?\.(?:full|melody)\.sheet|ref4|latent4|codes4|text4|guide4e)',path.name)
            if not entire and path.name not in removed and not (cache and cache[1]+'.wav' in removed):
                continue
            _local(path)
            if (entire and 'master.wav' in files and path.is_file() and
                    path.name not in files and _STEM.fullmatch(path.name)):
                unlisted.append(path.name)
                continue
            if not path.is_file() or (path.name not in files and path.name!='codes.json' and not cache):
                raise ValueError('Ce dossier contient des fichiers inconnus. Suppression annulée.')
            targets.append(path)
        if 'recover' in body:
            # Explicit, metadata-only recovery of interrupted pre-DEV6 splits.
            # Recheck the complete list before writing. Never delete on this path.
            if not whole or not unlisted or sorted(unlisted)!=body['recover']:
                raise ValueError('Les pistes ont changé. Actualise l’historique.')
            from .audio import read
            for name in unlisted:
                if not read(folder/name).shape[1]:
                    raise ValueError('Piste vide. Vérifie le dossier de la génération.')
            data.update(files=sorted(files+unlisted),separation='recovered')
            write_json(meta,data)
            return 0
        if unlisted:
            raise _UnlistedStems(sorted(unlisted))
        # A separate job has no master. Remove its index with the last stem.
        if entire or not keep:
            empty.append(folder)
        else:
            data['files']=keep
            updates.append((meta,data))
    # Re-evaluate dependencies under the same lock as deletion. A stale
    # confirmation must not authorize the loss of a newly interrupted job.
    keys={tid+'/'+name for tid,names in groups.items() for name in names}
    affected=[]
    for pending in _inventory(base):
        if pending['id'] in extras or (whole and pending['id'] in groups):
            continue
        for role,key in pending.get('requiredAudio',{}).items():
            if key in keys:
                affected.append(dict(id=pending['id'],title=pending.get('title',''),role=role,file=key))
    affected.sort(key=lambda d:(d['id'],d['role'],d['file']))
    if affected and body.get('confirmResumes')!=affected:
        raise _ResumeConflict(affected)
    # Stage only checked files on the same volume. Restore them if Windows
    # refuses a rename or an updated manifest cannot be written.
    stage=Path(tempfile.mkdtemp(prefix='.delete-',dir=base))
    paths=targets+[m for m,_ in updates]+[d/'take.json' for d in empty]
    journal=stage/'transaction.json'
    tx=dict(version=1,project=base.name,folder=stage.name,phase='moving',
            paths=[p.relative_to(base).as_posix() for p in paths],updates={})
    try:
        for i,(meta,data) in enumerate(updates):
            encoded=json.dumps(data,ensure_ascii=False).encode('utf8')
            tx['updates'][meta.relative_to(base).as_posix()]=hashlib.sha256(encoded).hexdigest()
            (stage/f'new{i}').write_bytes(encoded)
        write_json(journal,tx)
        for i,path in enumerate(paths):
            path.rename(stage/str(i))
        for i,(meta,_) in enumerate(updates):
            (stage/f'new{i}').replace(meta)
        tx['phase']='committed'
        write_json(journal,tx)
    except Exception:
        _restore_stage(base,stage,tx)
        raise
    try:
        _discard_stage(stage,tx)
    except OSError as exc:
        if all((stage/str(i)).is_file() for i in range(len(paths))):
            # Nothing irreversibly removed. Return every file to its owner.
            tx['phase']='moving'
            write_json(journal,tx)
            _restore_stage(base,stage,tx)
            raise ValueError('Suppression annulée. Fichier verrouillé, fichiers restaurés.') from exc
        # The operation has committed. The UI must refresh even if disk
        # cleanup needs another attempt after a player releases a lock.
        log.warning('ACE Music · nettoyage en attente · %s · %s',stage.name,exc)
    for folder in empty:
        try:
            folder.rmdir()
        except OSError:
            pass  # Never remove unlisted files.
    STATUS[base.name]=''
    return len(targets)


@ROUTES.post(API+'/delete')
async def delete_files(req):
    if req.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
        raise ValueError('Une requête JSON est requise.')
    body=await req.json()
    base=project(req.match_info['project'])
    with _EDIT:
        if isinstance(body,dict) and body.get('action')=='preview':
            _local(ROOT)
            _local(base)
            groups=body.get('groups')
            if (not isinstance(groups,dict) or not 1<=len(groups)<=512 or
                    not all(re.fullmatch('[a-f0-9]{32}',tid) and isinstance(names,list) and
                            all(isinstance(n,str) for n in names) for tid,names in groups.items())):
                raise ValueError('Liste de fichiers incorrecte.')
            annexes=_split_extras(base,groups) if body.get('stems') else {}
            return web.json_response(dict(deleted=0,linked=_attachments(base,groups),extras=annexes))
        try:
            count=_remove(base,body)
        except _LinkedFiles as exc:
            return web.json_response(dict(deleted=0,linked=exc.items))
        except _ResumeConflict as exc:
            return web.json_response(dict(deleted=0,affected=exc.items))
        except _UnlistedStems as exc:
            return web.json_response(dict(deleted=0,unlisted=exc.names))
    return web.json_response(dict(deleted=count,cleanup=any(base.glob('.delete-*'))))


@ROUTES.post(API+'/import')
async def upload(req):
    from .audio import decode
    from . import midi
    base=project(req.match_info['project'])
    data=await req.read()
    if req.query.get('type')=='musicxml':
        import subprocess
        import sys
        exe=os.environ.get('ACEMUSIC_ABC2XML') or shutil.which('abc2xml')
        if len(data)>524288:
            raise ValueError('Partition trop longue.')
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'score.abc'
            src.write_bytes(data)
            if exe and Path(exe).is_file():
                cmd=([sys.executable] if exe.lower().endswith('.py') else [])+[exe,str(src)]
            else:
                py=provision.helper(MODELS,'xml',resource_progress(base))
                cmd=[str(py),'-I','-c',
                     'import sys;from music21 import converter,musicxml;'
                     's=converter.parseData(sys.stdin.buffer.read().decode("utf8"),format="abc");'
                     'sys.stdout.buffer.write(musicxml.m21ToXml.GeneralObjectExporter(s).parse())']
            result=subprocess.run(cmd,cwd=tmp,capture_output=True,input=data,timeout=60)
            if result.returncode or b'<score-partwise' not in result.stdout:
                raise ValueError('Échec de la conversion MusicXML.')
            return web.Response(body=result.stdout,content_type='application/vnd.recordare.musicxml+xml')
    if req.query.get('type')=='midi':
        if len(data)>4_000_000:
            raise ValueError('MIDI trop volumineux.')
        result=midi.read(data,limit=8000)
        _check_parts(result['parts'])
        return web.json_response(result)
    x=decode(data,MODELS,resource_progress(base))
    take=Take(base,req.query.get('title','Source'),'influence' if req.query.get('role')=='influence' else 'import',staged=True)
    try:
        take.audio(x)
        if take.data['mode']=='import':
            from . import song_text
            title,text=song_text.tags(data,MODELS)
            if title:
                take.data['title']=title
            if any(text.values()):
                song_text.save(take.path/'master.wav',text)
        return web.json_response(take.publish())
    finally:
        take.discard_pending()


def _wav_response(path,request_headers):
    # The extension API writes a bytes-like body with its own Content-Length.
    # Read a short seek directly. Map longer spans without a second WAV copy.
    import mmap
    headers={'Accept-Ranges':'bytes'}
    request={k.lower():v for k,v in request_headers.items()}
    with path.open('rb') as stream:
        size=os.fstat(stream.fileno()).st_size
        start,end,status=0,size,200
        span=request.get('range','').strip()
        match=re.fullmatch(r'bytes=(\d*)-(\d*)',span,re.I)
        # Unknown units, multipart or If-Range without a validator: send 200.
        if match and 'if-range' not in request:
            a,b=match.groups()
            def invalid():
                return web.Response(status=416,body=b'',content_type='audio/wav',
                                    headers={**headers,'Content-Range':f'bytes */{size}'})
            if not (a or b) or max(len(a),len(b))>20:
                return invalid()
            if a:
                start=int(a)
                if b:
                    end=min(size,int(b)+1)
            else:
                start=max(0,size-int(b))
            if start>=end:
                return invalid()
            status=206
            headers['Content-Range']=f'bytes {start}-{end-1}/{size}'
        if end-start <= 1024*1024:
            stream.seek(start)
            body=stream.read(end-start)
        else:
            offset=start-start%mmap.ALLOCATIONGRANULARITY
            view=mmap.mmap(stream.fileno(),end-offset,access=mmap.ACCESS_READ,offset=offset)
            body=memoryview(view)[start-offset:]
    return web.Response(status=status,body=body,headers=headers,content_type='audio/wav')


def _text_source(req):
    from .song_text import is_upload
    base=project(req.match_info['project'])
    key=req.match_info['take']+'/'+req.match_info['name']
    src=source(base,key)
    _local((base/key).parent)
    _local(base/key)
    meta=src.parent/'take.json'
    _local(meta)
    if src.name not in json.loads(meta.read_text('utf8'))['files'] or not is_upload(src):
        raise ValueError('Sélectionne un morceau importé.')
    return src


@ROUTES.get(API+'/song-text/{take}/{name}')
def song_text(req):
    from .song_text import load
    with _EDIT:
        return web.json_response(load(_text_source(req)))


@ROUTES.post(API+'/song-text/{take}/{name}')
async def update_song_text(req):
    from .song_text import load,save
    if req.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
        raise ValueError('Une requête JSON est requise.')
    data=await req.json()
    with _EDIT:
        src=_text_source(req)
        # A history replay can edit just one field of a more recent import.
        if isinstance(data,dict) and set(data) in ({'caption'},{'lyrics'}):
            data={**load(src),**data}
        return web.json_response(save(src,data))


@ROUTES.get(API+'/file/{take}/{name}')
def download(req):
    base=project(req.match_info['project'])
    path=asset(base,req.match_info['take']+'/'+req.match_info['name'])
    fmt=req.query.get('format','wav')
    if fmt=='peaks' and path.suffix=='.wav':
        from .audio import waveform
        return web.json_response(waveform(path))
    if fmt in ('flac','mp3','aac','opus') and path.suffix=='.wav':
        from .audio import convert
        return web.Response(body=convert(path,fmt,MODELS,resource_progress(base)),content_type='audio/'+fmt)
    if path.suffix=='.wav':
        return _wav_response(path,req.headers)
    return web.FileResponse(path)


def _master_hissy(audio,progress):
    import gc
    import torch
    from .hissyfilter import apply
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        return apply(audio,1.,MODELS,device,progress)
    finally:
        gc.collect()
        if device.type=='cuda':
            torch.cuda.empty_cache()


# A preview must protect its source from deletion, but a short monitor
# request still in flight (e.g. after seeking) need not block WAV export.
_MASTER_PREVIEWS={}


def _publish_master(base,original,track,wav,seconds):
    suffix=' · Masterisé'
    title=original['title'].strip().removesuffix(suffix) or 'Morceau'
    title=title[:100-len(suffix)].rstrip()+suffix
    take=Take(base,title,'mastering',original['id']+'/'+track,staged=True)
    try:
        # Publish exactly the download bytes, without a second audio conversion.
        (take.path/'master.wav').write_bytes(wav)
        take.data['seconds']=seconds
        return take.publish()['id']
    finally:
        take.discard_pending()


@ROUTES.post(API+'/mastering/{take}')
async def track_mastering(req):
    """Audition is read-only. Each rendered export owns a separate master."""
    if req.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
        raise ValueError('Une requête JSON est requise.')
    data=await req.json()
    if not isinstance(data,dict) or data.get('action') not in ('measure','preview','render'):
        raise ValueError('Action de mastering incorrecte.')
    _check_session(data)
    from . import mastering
    base=project(req.match_info['project'])
    tid=req.match_info['take']
    track=data.get('track')
    if (not re.fullmatch('[a-f0-9]{32}',tid) or not isinstance(track,str)
            or not re.fullmatch(r'[a-z0-9_-]{1,36}\.wav',track)):
        raise ValueError('Piste de mastering incorrecte.')
    render=data['action']=='render'
    if data['action']!='measure':
        chain=mastering.Chain(False,data.get('denoising'),data.get('db'),
                              eq=data.get('eq'),rack=data.get('rack'))
    with _EDIT:
        folder=base/tid
        _local(folder)
        _local(folder/'take.json')
        take=_take_info(folder/'take.json')
        if track not in take['files'] or take.get('pending'):
            raise ValueError('Choisis une piste disponible dans la liste des morceaux terminés.')
        _local(folder/track)
        path=source(base,tid+'/'+track)
        if render and _BUSY.get(base.name,0)>_MASTER_PREVIEWS.get(base.name,0):
            raise ValueError('Un traitement est en cours. Réessaie à la fin du calcul.')
        _BUSY[base.name]=_BUSY.get(base.name,0)+1
        if data['action']=='preview':
            _MASTER_PREVIEWS[base.name]=_MASTER_PREVIEWS.get(base.name,0)+1
    try:
        from . import mastering_live as live
        key=live.source(path)
        if data['action']=='preview':
            block,trace=live.preview(key,chain,data.get('start'),data.get('frames'))
            meta=json.dumps(trace,separators=(',',':')).encode('ascii')
            return web.Response(body=block.T.astype('<f4',copy=False).tobytes()+meta,
                                headers={'X-Trace-Bytes':str(len(meta))})
        if not render:
            return web.json_response(dict(source=live.levels(key),rackSchema=mastering.fx.schema()))
        log.info('ACE Music · Mastering · Export WAV · réglages de l’écoute')
        result,stats=live.render(key,chain)
        wav=mastering.wav_bytes(result)
        headers={'X-Master-Levels':json.dumps(stats)}
        try:
            headers['X-Master-Take']=_publish_master(base,take,track,wav,stats['frames']/live.RATE)
        except (OSError,ValueError) as exc:
            # A project write failure must not cost the user the finished WAV.
            log.warning('ACE Music · Mastering · Enregistrement dans le Studio impossible · %s',exc)
        return web.Response(body=wav,content_type='audio/wav',headers=headers)
    finally:
        with _EDIT:
            if data['action']=='preview':
                _MASTER_PREVIEWS[base.name]-=1
                if not _MASTER_PREVIEWS[base.name]:
                    del _MASTER_PREVIEWS[base.name]
            _BUSY[base.name]-=1
            if not _BUSY[base.name]:
                del _BUSY[base.name]



def _local_midi(req):
    # The native synthesizer belongs to the SpaghUI machine. Remote
    # browsers can use their own Web MIDI outputs instead.
    from urllib.parse import urlsplit
    host = urlsplit('//'+req.headers.get('Host','')).hostname
    return host in ('localhost','127.0.0.1','::1') and req.headers.get('X-ACE-MIDI')=='1'


@ROUTES.get(API+'/midi-outputs')
def midi_outputs(req):
    if not _local_midi(req):
        return web.json_response(dict(supported=False,outputs=[]))
    import sys
    from . import midi_output
    return web.json_response(dict(supported=sys.platform=='win32',outputs=midi_output.devices()))


@ROUTES.post(API+'/midi-output')
async def midi_output_control(req):
    if not _local_midi(req) or len(await req.read())>4_000_000:
        raise ValueError('Commande MIDI locale invalide.')
    from . import midi_output
    return web.json_response(midi_output.command(await req.json()))


@ROUTES.post(API+'/midi')
async def midi_file(req):
    from .midi import write
    data=await req.json()
    parts=data['parts']
    _check_parts(parts)
    tempo=max(25,min(300,float(data['tempo'])))
    return web.Response(body=write(parts,tempo=tempo,tempo_map=data.get('tempoMap'),meter=data.get('meter')),content_type='audio/midi')


def _check_parts(parts):
    if not parts or sum(len(part['notes']) for part in parts)>32000:
        raise ValueError('Partition MIDI trop volumineuse ou vide.')
    for part in parts:
        for a,b,n,*_ in part['notes']:
            if not (0<=a<b<=601 and type(n) is int and 0<=n<=127):
                raise ValueError('Note MIDI non valide.')


def resource_progress(base):
    def report(message):
        if message:
            STATUS[base.name]=message
            log.info('ACE Music Flash · %s',message)
    return report


def _cpp_call(progress,method,*args,monitor=None,**kwargs):
    # Keep SpaghUI checkpoints on the job thread. A tool may start several
    # subprocesses, or get cancelled between started() and Popen().
    from concurrent.futures import ThreadPoolExecutor,wait
    active=[None]
    def started(server):
        active[0]=server
    progress('')
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(method,*args,started=started,**kwargs)
        try:
            while not future.done():
                wait([future],timeout=.12)
                progress('')
                if monitor is not None:
                    monitor()
            progress('')
            return future.result()
        except BaseException:
            while not future.done():
                server=active[0]
                if server is not None:
                    try:
                        server.interrupt()
                    except OSError:
                        pass
                wait([future],timeout=.08)
            raise


def _separate_master(take,x,cfg,progress):
    # Only advertise a complete set. Keep the published master on cancellation.
    staged=Take(take.path.parent,'','separate',staged=True)
    moved=[]
    try:
        progress('Pistes')
        split(staged,x,cfg,progress)
        progress('')
        files=list(staged.path.glob('s_*.wav'))
        if not files or not all(_STEM.fullmatch(f.name) for f in files):
            raise ValueError('Séparation incomplète.')
        with _EDIT:
            for f in files:
                target=take.path/f.name
                if target.exists():
                    raise ValueError('Une piste porte déjà ce nom.')
                f.rename(target)
                moved.append(target)
            take.data['separation']='done'
            take.publish()
    except BaseException:
        with _EDIT:
            for f in moved:
                f.unlink(missing_ok=True)
            take.data['separation']='failed'
            take.publish()
        raise
    finally:
        staged.discard_pending()


def _separator(name):
    # The empty ID is a deliberate selection of the native four-stem HDemucs.
    if not isinstance(name,str) or provision.retired_separator(name):
        return provision.DEFAULTS['sep']
    return name


def split(take,x,cfg,progress):
    from . import audio
    separator=_separator(cfg.get('sep'))
    progress('Séparation · '+(separator or 'HDemucs')+' · Préparation')
    if separator:
        from . import cpp_runtime
        stems=cpp_runtime.separate(MODELS,separator,x.T,progress,_cpp_call)
        tracks=((name,wav.T) for name,wav in stems.items())
        count=len(stems)
    else:
        tracks=audio.demucs(x,provision.demucs(MODELS,progress),progress)
        count=4
    for i,(name,wav) in enumerate(tracks,1):
        progress('')
        take.audio(wav,'s_'+name)
        progress('Séparation · Écriture des pistes',i,count)


def _dettato(x,take,progress,*,reuse=False):
    from . import dettato
    audio=memoryview(x.T).cast('B')
    digest=hashlib.sha256(audio).hexdigest()
    base=take.destination.parent
    data=None
    if reuse:
        candidates=(item for item in _inventory(base)
                    if (item.get('parent')==take.data['parent'] or item['id']+'/master.wav'==take.data['parent'])
                    and item.get('midiAudio')==digest and item.get('midiTracks',1)
                    and item.get('autoMidi') not in ('failed','stopped','running')
                    and 'score.mid' in item.get('files',[]) and not item.get('pending'))
        for item in sorted(candidates,key=lambda i:i['time'],reverse=True):
            try:
                raw=asset(base,item['id']+'/score.mid').read_bytes()
                if hashlib.sha256(raw).hexdigest()==item.get('midiDigest'):
                    data=raw
                    progress('Dettato · MIDI existant vérifié')
                    break
            except (OSError,ValueError):
                continue
    if data is None:
        data=dettato.transcribe(MODELS,x.T,progress,_cpp_call)
    take.data.update(midiAudio=digest,midiDigest=hashlib.sha256(data).hexdigest())
    return data


def _transcribe_midi(cfg,x,take,progress,*,reuse=False):
    from .midi import read
    engine=cfg.get('midi') or 'dettato'
    if engine=='dettato':
        data=_dettato(x,take,progress,reuse=reuse)
    else:
        from . import audiocpp as cpp
        recipe,binary=provision.tool(MODELS,'midi',engine,progress)
        progress('Traitement · '+recipe['family'])
        with tempfile.TemporaryDirectory() as tmp:
            data=_cpp_call(progress,cpp.transcribe,recipe,binary,x.T,tmp)
    tmp=take.path/'.score.mid.tmp'
    try:
        tmp.write_bytes(data)
        tmp.replace(take.path/'score.mid')
    finally:
        tmp.unlink(missing_ok=True)
    take.data['midiEngine']=engine
    try:
        parts=read(data)['parts']
    except (ValueError,OverflowError):
        log.warning('ACE Music · MIDI enregistré mais non lisible dans le piano roll')
    else:
        take.data['midiTracks']=len(parts)
        log.info('ACE Music · %s · %d piste(s) · %s',engine,len(parts),
                 ', '.join(str(part['name']) for part in parts[:24]))


# Qwen3-ASR recognizes more languages than its forced aligner can time.
_TIMED_ASR_LANGUAGES=frozenset('zh en yue fr de it ja ko pt ru es'.split())


def _edit_transcription(cfg,recipe,binary,x,tmp,progress):
    from . import audiocpp as cpp
    selected=cfg.get('editAsrLanguage') or 'fr'
    if not isinstance(selected,str) or not re.fullmatch(r'auto|[a-z]{2,3}',selected):
        raise ValueError('Langue de transcription incorrecte.')
    language=None if selected=='auto' else selected
    timed=recipe['family']!='qwen3_asr' or language is None or language in _TIMED_ASR_LANGUAGES
    progress('Édition · Paroles · '+selected+(' · avec horodatage' if timed else ' · sans horodatage'))

    def recognize(with_times):
        return _cpp_call(progress,cpp.lyrics,recipe,binary,x.T,tmp,language=language,
                         trim_overlap=with_times,timestamps=with_times)
    try:
        return recognize(timed),timed
    except cpp.TimestampError:
        if not timed:
            raise
        # The first server is closed. Check for cancellation on the job thread,
        # then retry just the recognition with the same PCM and language.
        progress('Édition · Échec de l’horodatage · nouvelle tentative sans horodatage')
        return recognize(False),False


def aux(mode,cfg,x,take,lookup,progress):
    from . import audiocpp as cpp
    if mode in ('svc','svs'):
        ref=lookup(cfg.get('alt',''))
        if mode=='svs':
            for field in ('refMeta','targetMeta'):
                if not cfg.get(field,'').strip():
                    raise ValueError('Renseigne les deux listes de segments avant la synthèse.')
                json.loads(cfg[field])
    if mode=='midi':
        return _transcribe_midi(cfg,x,take,progress,reuse=True)
    recipe,binary=provision.tool(MODELS,mode,cfg.get(mode,''),progress)
    progress('Traitement · '+recipe['family'])
    with tempfile.TemporaryDirectory() as tmp:
        if mode=='asr':
            if cfg.get('editAsr'):
                result,timed=_edit_transcription(cfg,recipe,binary,x,tmp,progress)
                if not timed:
                    take.data['asrTextOnly']=True
            else:
                result=_cpp_call(progress,cpp.lyrics,recipe,binary,x.T,tmp,language=cfg.get('language') or None)
            write_json(take.path/'words.json',result)
            take.text('lyrics.txt',result['text'])
        else:
            from .audio import read
            ref=read(lookup(cfg.get('alt','')))
            if mode=='svc':
                result=_cpp_call(progress,cpp.convert,recipe,binary,x.T,ref.T,tmp,options={'pitch_shift':int(cfg.get('pitch',0))})
            else:
                result=_cpp_call(progress,cpp.synthesize,recipe,binary,ref.T,json.loads(cfg['refMeta']),
                                      json.loads(cfg['targetMeta']),x.shape[1],tmp)
            take.audio(result.T)


def _studio_settings(raw):
    cfg=json.loads(raw)
    if not isinstance(cfg,dict):
        raise ValueError('Configuration studio incorrecte.')
    cfg['sep']=_separator(cfg.get('sep'))
    cfg.pop('refresh',None)  # SheetSage2 is always fresh for Audio covers.
    cfg.pop('denoise',None)
    cfg.pop('denoiseVersion',None)
    cfg.pop('musicMotifs',None)  # Obsolete DEV25j switch, including resumed jobs.
    cfg.pop('masteringState',None)  # Keep the mastering editor independent of generation.
    # Piano snapshots belong to the workflow/project only. Never copy them
    # to a render or forward them to Flash when resuming older generations.
    for field in ('abcInstruments','parts','midiTempoMap','staffMeter','staffView','pianoOrigin','pianoEngine',
                  'pianoEdited','pianoLink','guideScope','autoScoreId','guideTake','actionSource','retakeEditor','editAsr'):
        cfg.pop(field,None)
    return cfg


def _audio_score(src,samples,melody,force,progress,check,*,prefer_embedded=False,sheet_model='sheetsage2'):
    """Cache only raw SheetSage2 output. The editor and pitch controls are separate."""
    from . import audio as au
    kind='melody' if melody else 'full'
    refined=sheet_model!='sheetsage2'
    if refined:
        from . import sheet_refined
        signature=sheet_refined.identity(sheet_model)
        name=sheet_refined.NAMES[sheet_model]
        cache=src.with_suffix('.'+sheet_model+'.'+kind+'.sheet')
    else:
        name='SheetSage2'
        cache=src.with_suffix('.'+kind+'.sheet')
    legacy=src.with_suffix('.'+kind+'.abc')
    embedded=src.parent/'score.abc'
    # Outside ACE Cover a master's own score remains a fallback. Old
    # unverified ABC caches get rebuilt once.
    if not refined and prefer_embedded and src.name=='master.wav' and embedded.is_file() and not embedded.is_symlink():
        # ACE covers start from the source take's own notation, even if a
        # previous Studio run already transcribed its WAV. Never use a
        # master's guide for a stem, preview or another selected file.
        from .composer import completed_abc_prefix
        try:
            own=embedded.read_text('utf-8-sig') if embedded.stat().st_size<=4*262144 else ''
            if _flash_score(own) and _flash_score(completed_abc_prefix(own+'\n')):
                return own,'partition Flash de la génération'
        except (OSError,UnicodeError):
            pass
    elif not refined and not prefer_embedded and not force and not cache.exists() and not legacy.exists() and src.name=='master.wav' and embedded.is_file():
        abc=embedded.read_text('utf8')
        if _flash_score(abc):
            return abc,'partition Flash de la génération'

    # au.read returns canonical 48 kHz float stereo. Hash the interleaved samples
    # in place, without allocating a second copy of the track.
    checksum=hashlib.sha256(memoryview(samples.T).cast('B')).hexdigest()
    identity=dict(version=2 if src.name=='master.wav' else 1,track=src.parent.name+'/'+src.name,kind=kind,pcm=checksum,
                  models=signature if refined else [m['revision'] for m in provision.SHEET])
    if not force and cache.is_file():
        try:
            entry=json.loads(cache.read_text('utf8'))
            abc=entry.get('abc') if isinstance(entry,dict) else None
            if (_flash_score(abc,melody) and entry.get('source')==identity and
                    entry.get('digest')==hashlib.sha256(abc.encode()).hexdigest()):
                return abc,f'cache {name} vérifié · '+kind
        except (OSError,ValueError):
            pass
        log.info('ACE Music · cache ABC invalide ou source modifiée · nouvelle transcription')
    elif not refined and not force and legacy.exists():
        log.info('ACE Music · ancien cache ABC sans empreinte · nouvelle transcription')

    dirs=sheet_refined.prepare(MODELS,sheet_model,progress) if refined else provision.sheet(MODELS,progress)
    progress('SheetSage2')
    if refined:
        progress(name+' · analyse de la partition')
    abc=au.transcribe(src,MODELS,melody,check,dirs,samples)
    if not _flash_score(abc,melody):
        raise ValueError(f'Partition {name} incompatible avec Flash. Le cache précédent est conservé.')
    check()
    payload=dict(source=identity,abc=abc,digest=hashlib.sha256(abc.encode()).hexdigest())
    # Publish score and identity together, even for overlapping requests.
    tmp=cache.with_name('.'+uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
        tmp.replace(cache)
    finally:
        tmp.unlink(missing_ok=True)
    return abc,f'nouvelle transcription {name} · '+kind


def _generation_seed(base,cfg,seed,index):
    # Resolve at execution, including graph runs queued before the first result.
    size=1<<53
    mode=cfg.get('seedMode','fixed')
    if cfg['mode']=='resume':
        return seed
    if cfg.get('seedLinked') or cfg.get('seedBase',seed)!=seed:
        mode='fixed'
    if mode=='randomize':
        return randbits(53)
    if mode not in ('increment','decrement'):
        # Keep the original batch behaviour: fixed start, one offset per take.
        return (seed+index)%size
    step=1 if mode=='increment' else -1
    key=f"{cfg.get('seedSeries','')}:{seed}:{step}"
    path=base/'.seed-state.json'
    with _EDIT:
        counters=json.loads(path.read_text('utf8')) if path.exists() else {}
        current=counters.get(key,seed)
        counters[key]=(current+step)%size
        write_json(path,counters)
    return current


_WIRE_LOCK=RLock()
_WIRE_IDS={}


def _pcm_id(samples):
    digest=hashlib.sha256()
    for channel in samples:
        if channel.flags.c_contiguous:
            digest.update(memoryview(channel).cast('B'))
        else:
            # The disk master is interleaved. Bound scratch memory to 1 MiB.
            for start in range(0,len(channel),262144):
                digest.update(channel[start:start+262144].tobytes())
    return digest.hexdigest()


@lru_cache(maxsize=128)
def _wired_matches(path,stamp,digest):
    from .audio import read
    return _pcm_id(read(path))==digest


def _wired_source(base,audio,new_take,role):
    # Compare canonical stereo PCM, scoped to this project and role. Keep
    # manual imports separate. Only successful publications can be reused.
    from .audio import stereo
    samples=stereo(audio.samples,audio.rate)
    digest=_pcm_id(samples)
    slot=(base,role,digest)
    def remember(tid):
        if len(_WIRE_IDS)>=128:
            _WIRE_IDS.pop(next(iter(_WIRE_IDS)))
        _WIRE_IDS[slot]=tid
        return tid+'/master.wav'
    def candidates():
        cached=_WIRE_IDS.pop(slot,None)
        if cached:
            yield base/cached/'take.json'
        for path in base.glob('*/take.json'):
            if path.parent.name!=cached:
                yield path
    with _WIRE_LOCK:
        for meta in candidates():
            tid=meta.parent.name
            if not re.fullmatch('[a-f0-9]{32}',tid):
                continue
            try:
                _local(meta.parent)
                _local(meta)
                data=json.loads(meta.read_text('utf8'))
                if (not isinstance(data,dict) or data.get('id')!=tid or data.get('mode')!=role
                        or data.get('wiredPCM')!=digest or 'master.wav' not in data.get('files',[])):
                    continue
                path=meta.with_name('master.wav')
                _local(path)
                if _wired_matches(path,_stamp(path),digest):
                    return remember(tid)
            except (OSError,ValueError,TypeError,RuntimeError,EOFError,RecursionError):
                continue
        take=new_take('Entrée audio B' if role=='influence' else 'Entrée audio',role)
        take.audio(samples)
        take.data['wiredPCM']=digest
        take.publish()
        return remember(take.path.name)


def execute(audio,prompt,lyrics,abc,seed,studio,artwork=None,command='',*,checkpoint):
    cfg=_studio_settings(studio)
    token=_launch(cfg,command)
    pid=cfg.get('project')
    _record_run(pid,token,'started')
    try:
        result=_execute(audio,prompt,lyrics,abc,seed,cfg,artwork,checkpoint)
    except Exception as exc:
        _record_run(pid,token,'failed',str(exc) or 'Interrompu')
        raise
    _record_run(pid,token,'completed')
    return result


def _execute(audio,prompt,lyrics,abc,seed,cfg,artwork,checkpoint):
    from . import audio as au
    from .transpose import transpose,shift_vocal
    if cfg.get('mode')=='mastering':
        raise ValueError('Dans Édition → Mastering, utilise « Exporter le master · WAV » ou « Exporter la source · WAV » selon les réglages actifs.')
    cfg.update(prompt=prompt,lyrics=lyrics,seed=int(seed))
    mode=cfg.setdefault('mode','cover')
    cfg.pop('coverFormat',None)
    if mode=='cover' and cfg.get('coverMethod','studio') not in ('studio','ace'):
        raise ValueError('Méthode de reprise incorrecte.')
    ace_cover=mode=='cover' and cfg.get('coverMethod')=='ace'
    if ace_cover and not prompt.strip() and not (cfg.get('variations') or '').strip():
        raise ValueError('Reprise ACE · renseigne la description du morceau.')
    from .cover import code_count
    for internal in ('composerResume','resumeKind','lmComplete','cutSamples'):
        cfg.pop(internal,None)
    if mode=='plan':
        cfg['plan']=''
    if mode in ('compose','plan'):
        # Resolve older workflows even when queued without opening the editor.
        choice=cfg.setdefault('composeScore','auto' if cfg.get('autoABC',False) else 'none')
        if choice not in ('auto','abc','none'):
            raise ValueError('Choisis une source de partition dans Composer.')
        cfg['autoABC']=choice=='auto'
        if choice=='abc':
            from .cover import score_lf
            abc=score_lf(abc).removeprefix('\ufeff')
            _require_flash_score(abc)
            log.info('ACE Music · Composer · ABC fourni · %d caractères · %s',len(abc),hashlib.sha256(abc.encode()).hexdigest()[:12])
        else:
            abc=''
    elif mode=='score':
        # A standalone Flash score has no audio parent, even in saved settings.
        cfg['src']=''
        abc=''
    base=project(cfg.get('project') or uuid4().hex)
    pid=base.name
    check=checkpoint or (lambda:None)
    meter=StudioProgress(checkpoint,mode)
    def progress(label,a=0,b=0):
        check()
        if label:
            meter.stage(label,a,b)
            message=label+(f' · {a}/{b}' if b>1 else '')
            STATUS[pid]=message
            if label=='Décodage' and b>1 and a!=b:
                return
            if label=='abc' and a:
                return  # The LM logs ABC throughput every 250 tokens.
            if label not in ('music','abc','plan') or a%250==0:
                log.info('ACE Music Flash · %s',message)
    def lookup(key):
        return source(base,key)
    key=cfg.get('src','')
    title=cfg.get('title','') or mode.capitalize()
    active_seed=None
    staged=[]
    def new_take(*args):
        t=Take(base,*args,staged=True)
        staged.append(t)
        return t
    with _EDIT:
        _BUSY[pid]=_BUSY.get(pid,0)+1
    try:
        progress('Préparation')
        meter.advance(1)
        selected_master=cfg.pop('retakeMaster',None)
        if mode=='retake' and audio is not None and (not key or selected_master!=key):
            raise ValueError('Sélectionne la piste dans Édition et confirme son utilisation à la place du câble Source.')
        # A click on a completed result explicitly targets that master, even
        # when the graph supplies a different audio input for normal jobs.
        selected_score=cfg.pop('partitionMaster',None)
        local_source=cfg.pop('actionSource',None)
        if 'editAsr' in cfg and (mode!='asr' or local_source is None):
            raise ValueError('Transcription sans fichier d’origine.')
        if mode in ('edit','separate','asr','svc','svs') and local_source is not None:
            if not isinstance(local_source,str) or not local_source or local_source!=key:
                raise ValueError('La piste sélectionnée a changé. Relance l’action.')
            if mode=='asr' and 'editAsr' in cfg:
                # The editor stays on the imported file. Only a vocal stem separated
                # directly from that file may replace it as the recognizer's input.
                original=lookup(key)
                vocal=cfg['editAsr']
                if vocal=='@separate':
                    if original.name!='master.wav':
                        raise ValueError('Choisis le morceau entier avant de séparer la voix.')
                elif vocal!=key:
                    path=lookup(vocal)
                    meta=path.with_name('take.json')
                    if path.name not in ('s_vocals.wav','s_vocal.wav') or meta.is_symlink() or not meta.is_file():
                        raise ValueError('Piste vocale indisponible.')
                    stem=_take_info(meta)
                    if (stem['mode']!='separate' or stem.get('parent')!=key or stem.get('pending')
                            or path.name not in stem['files']):
                        raise ValueError('Cette piste vocale n’appartient pas au morceau sélectionné.')
                    key=vocal
        elif mode in ('partition','midi') and selected_score is not None:
            # source() below validates project containment and WAV type for
            # both masters and explicitly selected stems.
            if not isinstance(selected_score,str) or not selected_score:
                raise ValueError('Morceau à transcrire incorrect.')
            key=selected_score
        elif audio is not None and mode not in ('compose','score','plan','mix','resume','retake'):
            key=_wired_source(base,audio,new_take,'import')
        src=lookup(key) if key and mode not in ('compose','score','plan','mix','resume') else None
        x=au.read(src) if src else None
        if mode not in ('compose','score','plan','cover','mix','resume') and x is None:
            raise ValueError('Sélectionne ou importe un morceau.')
        seconds=30 if mode=='resume' else float(cfg.get('duration',0)) or (x.shape[1]/au.RATE if x is not None else 30)
        if cfg.get('natural') and mode in ('compose','score','plan'):
            seconds=-1
        edit=None
        flash_edit=mode=='retake' and 'flashEdit' in cfg
        if not flash_edit and not (seconds==-1 and mode in ('compose','plan','score')) and not .04<=seconds<=600:
            raise ValueError('Durée requise entre 0,04 et 600 secondes.')
        plan=cfg.get('plan','')
        prefix=[]
        if mode in LABELS:
            render_settings(cfg)
        if mode in ('cover','transcribe'):
            from .cover import score_lf,melody_guide
            if mode=='transcribe' or cfg.get('scoreSource')!='abc':
                if src is None:
                    raise ValueError('Importe une référence ou choisis la partition ABC.')
                if ace_cover:
                    # ACE removes chord names only after reading the full score.
                    abc,origin=_audio_score(src,x,False,False,progress,check,prefer_embedded=True,
                                            sheet_model=cfg.get('sheetModel','sheetsage2'))
                else:
                    # One fresh analysis per request, shared by every take in this batch.
                    abc,origin=_audio_score(src,x,bool(cfg.get('melody')),True,progress,check,
                                            sheet_model=cfg.get('sheetModel','sheetsage2'))
            else:
                origin='éditeur ou entrée ABC'
                abc=abc.removeprefix('\ufeff') if abc else ''
            abc=score_lf(abc)
            if mode=='cover':
                _require_flash_score(abc)
            if cfg.get('melody') and not ace_cover:
                abc=melody_guide(abc)
            abc=shift_vocal(transpose(abc,max(-12,min(12,int(cfg.get('transpose',0))))),
                            max(-2,min(2,int(cfg.get('octave',0)))))
        if mode=='cover':
            from .cover import prepare
            abc=prepare(cfg,abc)
            if cfg.get('sheetModel')=='refined' and cfg.get('scoreSource','audio')=='audio':
                # One complete ABC rest per staff, before the first section.
                # Only shift the working guide, never the raw transcription or a saved ABC.
                header=re.search(r'(?m)^K:[^\n]*\n',abc)
                if not header:
                    raise ScoreError('Cover · Refined · en-tête ABC incomplet.')
                start=header.end()
                abc=abc[:start]+'V: Vocal\nZ|\nV: Ins\nZ|\n'+abc[start:]
                _require_flash_score(abc)
                origin+=' · décalage ABC +1 mesure'
            if ace_cover:
                from .cover import ace_guide
                abc,seconds=ace_guide(cfg,abc,seconds,from_audio=x is not None)
                log.info('ACE Music · Cover · Reprise ACE 0.4.3 · %s · %.2f s',origin,seconds)
        if mode in ('cover','transcribe'):
            log.info('ACE Music · ABC · %s · A %s · LF · %d caractères · %s',
                     origin,key or '—',len(abc),hashlib.sha256(abc.encode()).hexdigest()[:12])
        if mode=='resume':
            try:
                item=asset(base,cfg.get('resumeId','')+'/codes.json')
                manifest=_take_info(item.parent/'take.json')
                if not manifest.get('pending') or manifest.get('resumeIssue'):
                    raise ValueError(manifest.get('resumeIssue','Génération déjà terminée.'))
                previous=_studio_settings((item.parent/'settings.json').read_text('utf8'))
                kind=_origin(previous)
                prefix,plan,abc=_read_resume(item.parent,kind=='cover' or 'score.abc' in manifest['files'])
            except (OSError,ValueError,TypeError,OverflowError) as exc:
                raise ValueError('Reprise impossible · '+str(exc).removeprefix('Reprise impossible · ')) from exc
            # Never inherit options from the editor, even for older takes.
            cfg=dict(previous,mode='resume',project=pid,batch=1,resumeKind=kind,composerResume=kind=='compose')
            key=cfg.get('src','')
            title=cfg.get('title') or 'Reprise'
            seed=int(previous['seed'])
            cfg['plan']=plan
            seconds=float(previous.get('targetSeconds',30))
            cfg['lmComplete']=_codes_ready(manifest,seconds,len(prefix))
            if not cfg['lmComplete']:
                ref=cfg if kind=='cover' else cfg.get('composeInfluence',{}) if kind=='compose' else {}
                if ref.get('influence') and not _style_mode(kind,ref):
                    b=ref.get('influenceSrc')
                    try:
                        lookup(key if b=='@source' else b)
                    except ValueError as exc:
                        raise ValueError('Reprise impossible · référence B d’origine introuvable.') from exc
            if kind=='retake':
                try:
                    x=au.read(lookup(key))
                except ValueError as exc:
                    raise ValueError('Reprise impossible · master original introuvable ou invalide.') from exc
                # DEV5a and earlier rounded down on an 80 ms grid.
                n=int(cfg['cutSamples']) if 'cutSamples' in cfg else 2*int(float(cfg.get('cut',0))*12.5)*1920
                if not 0<n<=min(x.shape[1],len(prefix)*1920):
                    raise ValueError('Le début original ne correspond pas à la reprise.')
                cfg.update(cutSamples=n,cut=n/au.RATE)
        if flash_edit:
            from .flash_edit import FlashEdit,NAMES
            edit=FlashEdit(src,x,cfg,abc)
            abc,seconds,plan=edit.abc,edit.seconds,edit.plan
            if abc.strip():
                _require_flash_score(abc)
            title=cfg.get('title') or NAMES[edit.kind]
            if edit.kind!='vary' and edit.section and edit.section.cut_edge:
                progress('Coupe en bord de morceau')
        elif mode=='retake':
            # Legacy graph action without a flashEdit field.
            edit_settings(cfg)
            if src.name!='master.wav' or not (src.parent/'codes.json').is_file():
                raise ValueError('Sélectionne le master d’une génération Flash avec ses codes.')
            cut=code_count(cfg.get('cut',0))
            codes=json.loads((src.parent/'codes.json').read_text('utf8'))
            if not 0<cut<min(len(codes),code_count(seconds)) or cut*1920>x.shape[1]:
                raise ValueError('Le point de reprise dépasse les limites du morceau.')
            cfg.update(cutSamples=cut*1920,cut=cut/25,src=key)
            prefix=codes[:cut]
            # Only a one-shot, explicit override may replace the master's
            # own guide and plan. An editor or cable may belong to another take.
            use_editor=cfg.pop('retakeEditor',False) is True
            score_path=src.parent/'score.abc'
            if not use_editor or not abc.strip():
                abc=score_path.read_text('utf8') if score_path.is_file() else ''
            if abc.strip():
                _require_flash_score(abc)
            if not use_editor or not plan.strip():
                plan=(src.parent/'plan.txt').read_text('utf8')
                # Engine.run otherwise patches the master's plan with
                # unrelated Composer values, even after selecting its file.
                for field in ('bpm','keyscale','language','timesignature','caption'):
                    cfg.pop(field,None)
            cfg['autoABC']=bool(abc.strip())
            cfg['plan']=plan
        origin_mode=_origin(cfg)
        is_cover=origin_mode=='cover'
        is_composer=origin_mode=='compose'
        if mode=='resume':
            render_settings(cfg)
        render_label=LABELS.get(origin_mode)
        # Only new recordings use the listening chain. Retakes must preserve
        # the samples of the original section and all other jobs keep their format.
        listening_check=check if render_label else None
        # Keep legacy Cover fields separate, including when restoring an interrupted run.
        options=cfg if is_cover else cfg.get('composeInfluence',{}) if is_composer else {}
        selection=None
        if not isinstance(options,dict):
            raise ValueError('Réglages de la référence B incorrects.')
        style_mode=_style_mode(origin_mode,options)
        use_style=style_mode and bool(options.get('influenceSrc'))
        if use_style:
            placement=options.setdefault('stylePlacement','slot')
            if placement not in ('slot','turn','both'):
                raise ValueError('Emplacement de la référence Style incorrect.')
            # A Style clip precedes the whole song in a single DiT pass.
            cfg['preview']=False
        if use_style or (not style_mode and options.get('influence') and not cfg.get('lmComplete')):
            if is_composer and not (use_style and mode=='resume') and options.get('influenceSrc')=='@source':
                if audio is None:
                    raise ValueError('Connecte l’entrée Source ou choisis un autre audio B dans Composer.')
                # Freeze this input for the batch and for resuming it later.
                options['influenceSrc']=_wired_source(base,audio,new_take,'influence')
            if use_style:
                if mode=='resume':
                    selection=item.parent/'reference-style.npz'
                elif is_cover and options['influenceSrc']=='@source':
                    # The wired/selected A is already resolved, including a selected stem.
                    if not src:
                        raise ValueError('Choisis un morceau source ou une référence Style dans Cover.')
                    selection=src
                else:
                    selection=lookup(options['influenceSrc'])
            else:
                from .influence import selection as select_influence
                selection=select_influence(options,cfg.get('src') if mode=='resume' else key,lookup)
        launch=cfg.pop('composeRequest',None)
        if mode=='asr' and cfg.get('editAsr')=='@separate':
            # Only the explicit combined action creates stems. Publish them as an
            # ordinary separation, so a failed ASR can be retried without splitting again.
            progress('Édition · Séparation de la voix')
            stems=new_take('Pistes du morceau','separate',key)
            # The lyrics action never changes the multitrack preset.
            with meter.separating():
                split(stems,x,dict(cfg,sep='bs-roformer'),progress)
            check()
            vocal=next((name for name in ('s_vocals.wav','s_vocal.wav') if (stems.path/name).is_file()),None)
            if not vocal:
                raise ValueError('BS-RoFormer n’a pas produit de piste vocale. Vérifie le modèle de séparation.')
            # On Windows, mapping a WAV in .work can block the directory rename.
            stems.publish()
            x=au.read(stems.path/vocal)
            key=stems.data['id']+'/'+vocal
            meter.advance(55)
        if mode=='asr' and cfg.get('editAsr'):
            progress('Édition · Transcription · '+('mix complet' if key.endswith('/master.wav') else 'piste vocale' if key.endswith(('/s_vocals.wav','/s_vocal.wav')) else 'piste active'))
        take=new_take(title,mode,key)
        selection_id=cfg.pop('resultRequest',None)
        if not isinstance(selection_id,str) or not re.fullmatch('[a-f0-9]{32}',selection_id):
            selection_id=None
        if selection_id:
            take.data['resultRequest']=selection_id
        request=cfg.pop('editorRequest',None)
        if not isinstance(request,str) or not re.fullmatch('[a-f0-9]{32}',request):
            request=None
        if request and mode in ('plan','score','transcribe','partition','midi'):
            take.data['editorRequest']=request
        if artwork is not None and mode not in ('compose','cover','plan','score','retake','resume'):
            artwork.convert('RGB').save(take.path/'cover.png')
        if mode in ('compose','cover','plan','score','retake','resume'):
            meter.advance(3)
            from .engine import generate
            if render_label and cfg[origin_mode+'Hissy']:
                from .hissyfilter import ensure_weights
                ensure_weights(MODELS,progress)
            installed=library.flash(library.index())
            choice=cfg.get('model','')
            if edit and edit.codes is None and not installed and choice in ('','auto',None):
                choice='bf16'
            model=provision.flash(MODELS,installed,choice,progress)
            cfg['model']=model.name
            log.info('ACE Music · checkpoint · %s',model)
            meter.advance(4)
            reference=edit
            if edit:
                edit.prepare_audio(MODELS,progress,model)
            if use_style:
                from . import composer_style
                reference=(composer_style.load_copy(selection) if mode=='resume' else
                           composer_style.prepare(selection,options,MODELS,model,progress,check,scope=render_label))
                log.info('ACE Music · %s · Style 0.4.3 · %s · %.2f – %.2f s',
                         render_label,placement,reference['start'],reference['end'])
            elif selection:
                from .influence import prepare as prepare_influence
                reference=prepare_influence(selection,MODELS,model,progress)
                options['influence']=reference['strength']
            count=max(1,min(8,int(cfg.get('batch',1)))) if mode not in ('plan','score') else 1
            # One stable group per launch, independent of title, source and seed.
            batch_id=take.path.name
            separate=mode not in ('plan','score') and cfg.get('coverStems' if is_cover else 'stems') is True
            for i in range(count):
                meter.begin(i,count,separate)
                if i:
                    take=new_take(title+' · '+str(i+1),mode,key)
                if edit:
                    take.data.update(flashEdit=edit.kind,editStart=edit.frame/25)
                    if edit.gain is not None and edit.kind!='vary':
                        take.data['listeningGain']=edit.gain
                        if edit.gain_only:
                            take.data['listeningGainOnly']=True
                if mode=='retake' and selection_id:
                    take.data.update(resultRequest=selection_id,retakeIndex=i+1,retakeCount=count)
                if artwork is not None:
                    artwork.convert('RGB').save(take.path/'cover.png')
                current=_generation_seed(base,cfg,int(seed),i)
                cfg['seed']=current
                styles=[s.strip() for s in cfg.get('variations','').splitlines() if s.strip()]
                if styles and mode in ('compose','cover'):
                    cfg['prompt']=(prompt+' · ' if prompt.strip() or not ace_cover else '')+styles[i%len(styles)]
                # Each saved take replays its own seed and resolved direction once.
                settings=dict(cfg,seed=current,seedMode='fixed',batch=1,abc=abc,targetSeconds=seconds)
                # The original guide can still condition Flash. A replaced
                # section needs its own transcription on the finished WAV.
                new_score_needed=edit is not None and edit.kind in ('cut','insert','rewrite')
                if new_score_needed:
                    settings.update(abc='',autoABC=False)
                for k in ('seedBase','seedLinked','seedSeries','spinId'):
                    settings.pop(k,None)
                if mode in ('cover','compose'):
                    settings['variations']=''
                if mode=='cover':
                    settings.update(scoreSource='abc',octave=0,transpose=0,melody=False)
                    if ace_cover and not float(cfg.get('duration') or 0) and cfg.get('bpm'):
                        # The saved ABC is already at the requested tempo.
                        settings['duration']=seconds
                    if key:
                        settings['src']=key
                elif mode=='resume':
                    settings['src']=previous.get('src','')
                write_json(take.path/'settings.json',settings)
                if cfg.get('coverFormat'):
                    take.text('cover_lyrics.txt','[Instrumental]' if cfg.get('instrumental') else cfg['lyrics'])
                take.data.update(seed=current,originMode=origin_mode)
                if is_composer and isinstance(launch,str) and re.fullmatch('[a-f0-9]{32}',launch):
                    take.data['composeRequest']=launch
                if is_cover:
                    take.data.update(coverBatch=batch_id,coverIndex=i+1,coverCount=count)
                    if cfg.get('coverMethod')=='ace':
                        take.data['coverMethod']='ace'
                elif is_composer:
                    take.data.update(composeBatch=batch_id,composeIndex=i+1,composeCount=count)
                if use_style:
                    take.data.update(influenced=True,stylePlacement=placement,
                                     styleStart=reference['start'],styleEnd=reference['end'])
                elif not style_mode and options.get('influence'):
                    take.data.update(influenced=True, influence=options['influence'])
                validated=None
                style_saved=False
                def ready(value,score,tokens,partial=False,preview=None):
                    nonlocal plan,validated,style_saved
                    if use_style and not style_saved:
                        composer_style.save_copy(take.path/'reference-style.npz',reference)
                        style_saved=True
                    # Never publish a checkpoint which our resume path rejects.
                    auto_score=cfg.get('autoABC')
                    if mode=='compose' and auto_score and not score:
                        # Flash continues without ABC if no complete bar survived.
                        # Store the actual conditioning for this take only.
                        if validated is None:
                            settings.update(autoABC=False,composeScore='none',abc='')
                            write_json(take.path/'settings.json',settings)
                            validated=''
                        auto_score=False
                    if mode!='plan' and score!=validated and (score or mode=='score' or is_cover or auto_score):
                        _require_flash_score(score)
                        validated=score
                    plan=value
                    take.text('plan.txt',plan)
                    # A continuation can stop before its guide ends. Wait for
                    # the actual WAV before attaching a score to that take.
                    if not new_score_needed and not (edit and edit.kind=='continue'):
                        take.text('score.abc',score)
                    if tokens:
                        write_json(take.path/'codes.json',tokens)
                        if edit:
                            take.data.update(generated=len(tokens)/25,lmComplete=True)
                            return
                        if preview is not None:
                            take.audio(preview,'preview',listen=listening_check)
                        take.data.update(pending=True,generated=len(tokens)/25,lmComplete=not partial)
                        take.publish()
                # The first partial result can arrive minutes after sampling starts.
                active_seed=dict(id=take.path.name,mode=mode,originMode=origin_mode,seed=current)
                with _EDIT:
                    _ACTIVE_SEEDS[pid]=active_seed
                out=generate(model,cfg,abc,current,seconds,prefix,progress,ready,reference)
                if out is not None:
                    if prefix and (mode=='retake' or cfg.get('resumeKind')=='retake'):
                        n=cfg['cutSamples']
                        if out.shape[1]<n:
                            raise ValueError('La génération est plus courte que le début à conserver.')
                        out[:,:n]=x[:,:n]
                        fade=min(4800,out.shape[1]-n,x.shape[1]-n)
                        if fade>0:
                            import numpy as np
                            w=np.linspace(0,1,fade)
                            out[:,n:n+fade]=x[:,n:n+fade]*(1-w)+out[:,n:n+fade]*w
                    started=time.perf_counter()
                    if is_composer:
                        # Automatic 3 dB spectral cleanup of the completed
                        # composition only, after decode and before loudness.
                        from .variation_denoise import denoise
                        from .sheet_audio import _listening_samples
                        progress('Composer · Débruitage automatique · 3 dB')
                        # Preserve the existing isolated PCM repair before an
                        # FFT can spread a corrupt sample to neighboring frames.
                        out=denoise(_listening_samples(out.T,0,out.shape[1]).T,3.,check)
                    if render_label:
                        progress('Master 24 bits · niveau et limiteur')
                    varying=edit and edit.kind=='vary'
                    if varying:
                        take.audio(out,'raw')
                        from .mastering import Chain
                        out,gain=Chain(hissy=cfg.get('variationHissy') is True,denoising=False).render(out,check=check,
                            progress=progress,hissy_filter=_master_hissy)
                        take.audio(out)
                        take.data.update(listeningGain=gain,listeningGainOnly=True)
                        check()
                        log.info('ACE Music · Variation · WAV 32 bits flottants · cible -16 LUFS · gain %+.2f dB',
                                 20*math.log10(gain))
                    else:
                        take.audio(out,listen=listening_check)
                    if edit:
                        actual=take.data['seconds']
                        if edit.kind=='continue' and abc:
                            if actual==edit.seconds:
                                take.text('score.abc',abc)
                            else:
                                settings.update(abc='',autoABC=False)
                        plan=edit.output_plan(actual)
                        take.text('plan.txt',plan)
                        settings.update(plan=plan,targetSeconds=actual)
                        write_json(take.path/'settings.json',settings)
                        if edit.kind=='insert' and getattr(edit,'insert_state',None) is not None:
                            # Private, insertion-only checkpoint. Keep the exact
                            # LM plan separate from the displayed WAV duration.
                            write_json(take.path/'master.insertlm',dict(edit.insert_state,published_plan=plan))
                    latent=getattr(ready,'latent',None)
                    if latent is not None:
                        from .flash_edit import save_latent
                        if len(latent)!=(out.shape[1]+1919)//1920:
                            raise ValueError('Durées incompatibles entre le WAV et les latents Flash.')
                        save_latent(take.path/'master.wav',latent)
                    if render_label or varying:
                        # RMS, optional stem separation and the graph must all
                        # use exactly the same samples as the downloaded WAV.
                        if varying:
                            # The exact float32 samples are in memory. Don't map
                            # the WAV before the staged folder moves on Windows.
                            identical=edit.same_samples(out)
                            log.info('ACE Music · Variation · comparaison avec le WAV source · %s',
                                     'échantillons identiques' if identical else 'échantillons différents')
                        else:
                            out=au.read(take.path/'master.wav')
                        actual=out.shape[1]/au.RATE
                        duration=f'{actual:.2f} / {seconds:.2f} s' if seconds>0 else f'{actual:.2f} s · durée libre'
                        log.info('ACE Music · %s %s · %s · RMS dBFS par 10 s · %s',
                                 render_label or 'Variation',take.path.name[:5],duration,au.master_levels(out))
                    log.info('ACE Music · Écriture WAV 48 kHz · %.2f s',time.perf_counter()-started)
                if out is not None and separate:
                    take.data['separation']='running'
                # Publish the editor token with the final complete ABC, even for
                # batches without stems. No audio-to-MIDI job runs here.
                if request and i+1==count and (take.path/'score.abc').is_file():
                    take.data['editorRequest']=request
                take.data['pending']=False
                take.publish()
                if out is not None and separate:
                    with meter.separating():
                        _separate_master(take,out,cfg,progress)
                del out
                meter.item(100)
                if cfg.get('spinId') and mode=='compose':
                    # Signal Spin only after all post-processing finished.
                    take.data['spinId']=cfg['spinId']
        elif mode=='partition':
            # Reuse the master score, otherwise transcribe its ABC only.
            progress('Partition · Lecture de la source')
            from .cover import score_lf
            abc,origin=_audio_score(src,x,False,False,progress,check,
                                    sheet_model=cfg.get('sheetModel','sheetsage2'))
            log.info('ACE Music · Partition · %s · %s',origin,key)
            take.text('score.abc',score_lf(abc))
            check()
        elif mode=='transcribe':
            take.text('score.abc',abc)
        elif mode=='separate':
            with meter.separating():
                split(take,x,cfg,progress)
        elif mode=='mix':
            meter.advance(10)
            take.audio(au.mix(cfg.get('rows',[]),lookup))
            write_json(take.path/'mixer.json',cfg['rows'])
        elif mode=='edit':
            meter.advance(10)
            take.audio(au.edit(x,cfg,lookup))
        elif mode in ('asr','svc','svs','midi'):
            aux(mode,cfg,x,take,lookup,progress)
        else:
            raise ValueError('Mode inconnu.')
        check()
        meter.advance(99)
        data=take.publish()
        files=data['files']
        if not files:
            raise ValueError('Aucun fichier produit.')
        preferred=next((x for x in ('master.wav','s_drums.wav','score.abc','score.mid','lyrics.txt','plan.txt') if x in files),files[0])
        if mode=='separate':
            # A two-stem split can have a cover image but no drums.
            preferred='s_drums.wav' if 's_drums.wav' in files else next((name for name in files if _STEM.fullmatch(name)),None)
            if not preferred:
                raise ValueError('Aucune piste audio produite par la séparation.')
        if mode=='plan' and 'plan.txt' in files:
            preferred='plan.txt'
        path=take.path/preferred
        score=(take.path/'score.abc').read_text('utf8') if 'score.abc' in files else ''
        if path.suffix=='.wav':
            samples=au.read(path)
            rate=au.RATE
            if samples.size>MAX_SAMPLES:
                samples=au.resample_poly(samples,1,2,axis=1)
                rate//=2
                log.info('ACE Music · sortie graphe 24 kHz · master conservé à 48 kHz')
            output=Audio(samples.copy(),rate)
        else:
            from graph_values import InactiveOutput
            output=InactiveOutput('Cette action ne produit pas de piste audio.')
        check()
        STATUS[pid]='Terminé · '+data['title']
        log.info('ACE Music · %s',path)
        # The editor's plan can belong to a different song. Only expose a
        # generated plan or one attached to the exact master being analysed.
        if mode not in ('compose','cover','plan','score','retake','resume'):
            plan=''
            if mode in ('partition','midi','transcribe') and src is not None and src.name=='master.wav':
                saved=src.with_name('plan.txt')
                if saved.is_file():
                    plan=saved.read_text('utf8')
        return str(path),output,score,plan
    except Exception as exc:
        STATUS[pid]=str(exc) or 'Interrompu'
        raise
    finally:
        for job in staged:
            job.discard_pending()
        with _EDIT:
            if active_seed is not None and _ACTIVE_SEEDS.get(pid) is active_seed:
                del _ACTIVE_SEEDS[pid]
            _BUSY[pid]-=1
            if not _BUSY[pid]:
                del _BUSY[pid]
