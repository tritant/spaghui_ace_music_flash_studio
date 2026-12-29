"""Stereo 48 kHz WAV throughout. Cover and Composer masters use PCM24, other files use float32."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE=48000
LIMIT=600*RATE


def stereo(samples,rate):
    x=np.asarray(samples,dtype=np.float32)
    if x.ndim!=2 or not x.shape[1] or x.shape[1]>600*rate or not np.isfinite(x).all():
        raise ValueError('Audio vide, invalide ou supérieur à 10 minutes.')
    if len(x)==1:
        x=np.repeat(x,2,axis=0)
    if len(x)!=2:
        raise ValueError('Utilise une source mono ou stéréo.')
    if rate!=RATE:
        g=math.gcd(RATE,rate)
        x=resample_poly(x,RATE//g,rate//g,axis=1)
    return np.ascontiguousarray(x,dtype=np.float32)


def write(path,x):
    x=stereo(x,RATE)
    wavfile.write(str(path),RATE,x.T)
    return x


def _pcm24_frames(path):
    """Match the fixed header emitted by wave.writeframesraw for Studio masters."""
    import struct
    with open(path,'rb') as stream:
        header=stream.read(44)
        if header[8:40]!=struct.pack('<4s4sIHHIIHH4s',b'WAVE',b'fmt ',16,1,2,RATE,6*RATE,6,24,b'data'):
            return 0
        size=int.from_bytes(header[40:44],'little')
        if (header[:4]!=b'RIFF' or not 0<size<=LIMIT*6 or size%6
                or os.fstat(stream.fileno()).st_size!=44+size):
            raise ValueError('Master 24 bits incomplet ou invalide.')
    return size//6


def _unpack24(frames):
    raw=frames.astype(np.int32)
    value=raw[:,:,0] | (raw[:,:,1]<<8) | (raw[:,:,2]<<16)
    return ((value^0x800000)-0x800000).astype(np.float32)/np.float32(8388608)


def _mapped24(path,n):
    return np.memmap(path,dtype=np.uint8,mode='r',offset=44,shape=(n,2,3))


def read(path):
    n=_pcm24_frames(path)
    if n:
        # Keep interleaved layout for hashing/Dettato. Bound the scratch
        # storage for 10-minute songs instead of unpacking the whole file twice.
        frames=_mapped24(path,n)
        result=np.empty((n,2),dtype=np.float32)
        for start in range(0,n,4*RATE):
            result[start:start+4*RATE]=_unpack24(frames[start:start+4*RATE])
        return result.T
    rate,x=wavfile.read(str(path),mmap=True)
    if rate!=RATE or x.ndim!=2 or x.shape[1]!=2 or x.dtype!=np.float32:
        raise ValueError('Master non reconnu.')
    return x.T


def waveform(path):
    """Scan every stereo frame for peaks, with bounded decoding buffers."""
    packed=_pcm24_frames(path)
    if packed:
        # Each signed word spans the preceding byte and one PCM24 sample.
        # Include the last header byte for sample zero, then discard the low
        # byte by arithmetic shift. The last word ends exactly at EOF.
        raw=np.memmap(path,dtype=np.uint8,mode='r',offset=43,shape=(packed*6+1,))
        samples=np.ndarray((packed*2,),dtype='<i4',buffer=raw,strides=(3,))
    else:
        samples=read(path).T.reshape(-1)
    n=len(samples)//2
    if not 0<n<=LIMIT:
        raise ValueError('Audio vide ou supérieur à 10 minutes.')
    count=min(n,1000)
    edges=(np.arange(count+1,dtype=np.int64)*n//count)*2
    levels=np.empty(count,dtype=np.float32)
    for start in range(0,count,10):
        bounds=edges[start:start+11]
        block=samples[bounds[0]:bounds[-1]]
        if packed:
            block=block>>8
        levels[start:start+10]=np.maximum.reduceat(np.abs(block),bounds[:-1]-bounds[0])
    if packed:
        levels/=8388608
    if not np.isfinite(levels).all():
        raise ValueError('Échantillons audio invalides.')
    if count<1000:
        levels=levels[np.arange(1000)*count//1000]
    return dict(seconds=n/RATE,peaks=levels.clip(0,1).tolist())


def decode(raw,root=None,progress=None):
    if not raw:
        raise ValueError('Source vide')
    # Never allow an uploaded playlist to open local files or external URLs.
    exe=shutil.which('ffmpeg')
    if not exe and root is not None:
        from .provision import ffmpeg
        exe=ffmpeg(root,progress)
    if not exe:
        from io import BytesIO
        import soundfile as sf
        x,rate=sf.read(BytesIO(raw),dtype='float32',always_2d=True,frames=600*192000+1)
        return stereo(x.T,rate)
    cmd=[exe,'-nostdin','-v','error','-protocol_whitelist','pipe','-i','pipe:0',
         '-map','0:a:0','-vn','-t','600.1','-ar','48000','-ac','2','-f','f32le','pipe:1']
    p=subprocess.run(cmd,input=raw,capture_output=True,timeout=240)
    if p.returncode:
        raise ValueError('Décodage impossible. Essaie WAV ou FLAC. '+p.stderr.decode(errors='replace')[-240:])
    return stereo(np.frombuffer(p.stdout,dtype='<f4').reshape(-1,2).T,RATE)


def convert(path,fmt,root=None,progress=None):
    from .provision import ffmpeg
    exe=ffmpeg(root,progress) if root is not None else 'ffmpeg'
    codec={'flac':['flac','-sample_fmt','s32'],'mp3':['libmp3lame','-b:a','320k'],
           'opus':['libopus','-b:a','192k'],'aac':['aac','-b:a','256k']}[fmt]
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/('export.'+fmt)
        p=subprocess.run([exe,'-nostdin','-loglevel','error','-i',str(path),'-c:a',*codec,str(target)],
                       capture_output=True,timeout=300)
        if p.returncode:
            raise ValueError(p.stderr.decode(errors='replace')[-250:])
        return target.read_bytes()


def transcribe(source,root,melody,check,dirs,samples=None):
    from studio_log import log
    from .provision import private_env,sheet_args
    env=private_env(root)
    engine=dirs.get('sheetModel')
    if engine:
        from .sheet_refined import arguments, NAMES
        label=NAMES[engine]
        root=root/'sheetsage2_refined'
        py=dirs['python']
        runner=Path(__file__).with_name('sheet_refined_runner.py')
        env['NUMBA_CACHE_DIR']=str(root/'.numba-cache')
    else:
        label='SheetSage2'
        root=root/'sheetsage2'
        py=root/('.venv/Scripts/python.exe' if os.name=='nt' else '.venv/bin/python')
        runner=Path(__file__).with_name('sheetsage2_runner.py')
    if not py.is_file():
        raise ValueError(f'La préparation de {label} est incomplète. Relance la transcription.')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'result.json'
        options=arguments(dirs,Path(tmp)) if engine else ['--root',str(root),*sheet_args(dirs)]
        args=[str(py),'-I','-B',str(runner),'--audio',str(source),*options,'--out',tmp,'--result',str(out)]
        if source.name=='master.wav':
            from .sheet_audio import prepare
            pcm=Path(tmp)/'listening.f32'
            limited=bool(_pcm24_frames(source))
            samples=read(source) if samples is None else samples
            gain=prepare(samples.T,pcm,check,limited=limited)
            args.extend(['--listening-pcm',str(pcm)])
            if limited:
                log.info('ACE Music · %s · FLAC 24 bits · master déjà limité',label)
            else:
                log.info('ACE Music · %s · FLAC 24 bits · cible -16 LUFS · gain %+.2f dB',label,20*math.log10(gain))
        if melody:
            args.append('--melody-only')
        with subprocess.Popen(args,cwd=root,env=env) as child:
            try:
                while child.poll() is None:
                    check()
                    try:
                        child.wait(.3)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.kill()
        if child.returncode or not out.is_file():
            if engine:
                raise ValueError(f'{label} a échoué. Vérifie la console SpaghUI.')
            raise ValueError('SheetSage2 a échoué. Vérifie sa console et les révisions MERT.')
        result=json.loads(out.read_text('utf8'))
        if engine and result.get('abc_error'):
            raise ValueError(result['abc_error'])
        log.info('ACE Music · %s · %s · chargement %s s · transcription %s s · audio %s s',label,
                 result.get('device','?'),result.get('load_seconds','?'),
                 result.get('transcribe_seconds','?'),result.get('seconds','?'))
        if result.get('warnings'):
            log.warning('ACE Music · %s · %s',label,str(result['warnings'])[:500])
        if result.get('abc_error') or not result.get('abc','').strip():
            raise ValueError(result.get('abc_error') or 'Partition vide')
        return result['abc']


def master_levels(samples):
    """Summarize stereo RMS in 10 s blocks, without modifying any samples."""
    levels=[]
    for start in range(0,samples.shape[1],RATE*10):
        part=samples[:,start:start+RATE*10]
        power=np.einsum('ij,ij->',part,part,dtype=np.float64)/part.size
        levels.append(round(10*math.log10(max(power,1e-12))))
    return ' '.join(map(str,levels))


def demucs(audio,weights,progress):
    import torch
    from .hdemucs import hdemucs_high
    if not weights.is_file():
        raise ValueError('HDemucs manquant après la préparation automatique.')
    names=['drums','bass','other','vocals']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():
        model=hdemucs_high(sources=names)
        model.load_state_dict(torch.load(str(weights),map_location='cpu',weights_only=True))
        model.to(device).eval()
        backend='CUDA · '+torch.cuda.get_device_name() if device=='cuda' else 'CPU'
        progress('Séparation · HDemucs · '+backend)
        mix=resample_poly(audio,147,160,axis=1)
        mono=mix.mean(0)
        mean,std=float(mono.mean()),max(1e-7,float(mono.std()))
        mix=(mix-mean)/std
        n=mix.shape[1]
        chunk=441000
        overlap=44100
        out=np.zeros((4,2,n),np.float32)
        total=np.zeros(n,np.float32)
        ramp=np.linspace(0,1,overlap,dtype=np.float32)
        for start in range(0,n,chunk-overlap):
            progress('HDemucs',start,n)
            length=min(n-start,chunk)
            frame=np.zeros((2,chunk),np.float32)
            frame[:,:length]=mix[:,start:start+length]
            data=model(torch.from_numpy(frame[None]).to(device))[0,:,:,:length].float().cpu().numpy()
            window=np.ones(chunk,np.float32)
            if start:
                window[:overlap]=ramp
            if start+length<n:
                window[-overlap:]=ramp[::-1]
            out[:,:,start:start+length]+=data*window[:length]
            total[start:start+length]+=window[:length]
            if start+length>=n:
                break
        del model
        progress('Séparation · HDemucs · '+backend+' · 4 pistes calculées')
        if device=='cuda':
            torch.cuda.empty_cache()
        for name,x in zip(names,out):
            yield name,resample_poly(x/total*std+mean/4,160,147,axis=1)[:,:audio.shape[1]]


def mix(rows,lookup):
    if not isinstance(rows,list) or not 1<=len(rows)<=24:
        raise ValueError('Choisis 1 à 24 pistes.')
    solo=any(row.get('solo') for row in rows)
    out=None
    for row in rows:
        if row.get('mute') or solo and not row.get('solo'):
            continue
        x=read(lookup(row['src']))
        gain=10**(max(-80,min(12,float(row.get('db',0))))/20)
        pan=max(-1,min(1,float(row.get('pan',0))))
        shift=float(row.get('offset',0))
        if not -600<=shift<=600 or int(shift*RATE)+x.shape[1]>LIMIT:
            raise ValueError('Le mix dépasse 600 s. Réduis le décalage ou coupe la piste.')
        offset=int(shift*RATE)
        a,b=max(0,offset),max(0,-offset)
        n=x.shape[1]-b
        if n<=0:
            continue
        if out is None:
            out=np.zeros((2,n+a),np.float32)
        elif out.shape[1]<n+a:
            out=np.pad(out,((0,0),(0,n+a-out.shape[1])))
        out[:,a:a+n]+=x[:,b:b+n]*np.array([[min(1,1-pan)],[min(1,1+pan)]],np.float32)*gain
    if out is None:
        raise ValueError('Aucune piste audible.')
    return out


def edit(x,cfg,lookup):
    start=round(float(cfg.get('start',0))*RATE)
    end=round(float(cfg.get('end',0))*RATE) or x.shape[1]
    if not 0<=start<end<=x.shape[1]:
        raise ValueError('Sélection hors du morceau.')
    op=cfg['edit']
    if op=='trim':
        return x[:,start:end].copy()
    out=x.copy()
    section=out[:,start:end]
    if op=='cut':
        return np.concatenate((out[:,:start],out[:,end:]),axis=1)
    if op=='silence':
        section.fill(0)
    elif op in ('fadein','fadeout'):
        curve=np.linspace(0,1,end-start,dtype=np.float32)
        section*=curve if op=='fadein' else curve[::-1]
    elif op=='gain':
        section*=10**(max(-80,min(24,float(cfg.get('gain',0))))/20)
    elif op=='replace':
        alt=read(lookup(cfg.get('alt','')))
        if alt.shape[1]<end:
            raise ValueError('La piste de remplacement est trop courte pour cette zone.')
        n=min((end-start)//2,round(max(0,min(5,float(cfg.get('fade',.1))))*RATE))
        w=np.ones(end-start,np.float32)
        if n:
            w[:n]=np.linspace(0,1,n)
            w[-n:]=w[:n][::-1]
        section[:]=section*(1-w)+alt[:,start:end]*w
    else:
        raise ValueError('Édition inconnue.')
    return out
