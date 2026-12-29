"""Linear ACE Flash adapters. Only fresh stage instances receive projections."""
from contextlib import contextmanager
import json
import math
import re

from safetensors import safe_open
from studio_log import log
import torch
from torch import nn
from torch.nn import functional as F


def _path(name):
    from model_paths import resolve_model, roots
    if not isinstance(name,str) or not name.lower().endswith('.safetensors'):
        raise ValueError('Choisis un LoRA .safetensors.')
    key=name.replace('\\','/')
    if key.startswith(('/','~')) or ':' in key or '..' in key.split('/'):
        raise ValueError('Chemin LoRA non valide.')
    path=resolve_model('loras',key)
    if not path.is_file() or not any(path.is_relative_to(root) for root in roots('loras')):
        raise ValueError('LoRA introuvable dans models/loras ou la bibliothèque configurée : '+key)
    return path


def _pair_key(key,stage):
    # The recurrent LM visits layers 8–15 twice but owns just one physical copy.
    compact=re.fullmatch(r'(?:layers/)?(\d+)/([\w./]+)/([AB])',key)
    if compact and stage=='LM':
        index,leaf,side=compact.groups()
        leaf=leaf.replace('/','.')
        if '.' not in leaf:
            if leaf in ('gate_proj','up_proj','down_proj'):
                branch='mlp'
            elif leaf.startswith('in_proj_') or leaf=='out_proj':
                branch='linear_attn'
            else:
                branch='self_attn'
            leaf=branch+'.'+leaf
        name=f'layers.{index}.{leaf}'
    else:
        match=re.fullmatch(r'(.+)\.(?:lora_(A|B|down|up)(?:\.default)?(?:\.weight)?|(alpha))',key)
        if not match:
            raise ValueError(f'LoRA {stage} · tenseur non reconnu : {key}')
        name,side,alpha=match.groups()
        side={'down':'A','up':'B'}.get(side,side or alpha)
        name=name.removeprefix('base_model.model.')
        prefixes=('text_encoders.lm.','model.language_model.','language_model.model.','language_model.','model.','lm.') if stage=='LM' else (
            'model.diffusion_model.','diffusion_model.','dit.')
        for prefix in prefixes:
            if name.startswith(prefix):
                name=name[len(prefix):]
                break
        if stage=='DiT':
            name=name.removeprefix('model.').removeprefix('transformer.')
    if not re.fullmatch(r'layers\.(?:[0-9]|1[0-9]|2[0-3])\.(?:mlp|self_attn|linear_attn)\.\w+',name):
        raise ValueError(f'LoRA {stage} · cible incompatible : {key}')
    return name,side


def _config(path):
    side=path.with_name('adapter_config.json')
    if path.name not in ('adapter_model.safetensors','pytorch_lora_weights.safetensors') or not side.exists():
        return {}
    if side.resolve().parent!=path.parent or side.stat().st_size>1048576:
        raise ValueError('Fichier adapter_config.json non valide.')
    cfg=json.loads(side.read_text('utf-8-sig'))
    if not isinstance(cfg,dict) or str(cfg.get('peft_type','LORA')).upper()!='LORA' or any(
        cfg.get(k) for k in ('use_dora','fan_in_fan_out','modules_to_save','alpha_pattern','lora_bias')):
        raise ValueError('Cet adaptateur PEFT nécessite un LoRA linéaire standard.')
    return cfg


def _read(stage,path,strength,ck,check):
    config=_config(path)
    prefix='text_encoders.lm.' if stage=='LM' else 'model.diffusion_model.'
    names=set(ck.keys())
    with safe_open(str(path),framework='pt',device='cpu') as src:
        meta=src.metadata() or {}
        target=meta.get('target','').lower()
        if target in ('lm','dit') and target!=stage.lower():
            raise ValueError(f'{path.name} cible le {target.upper()}. Change de sélecteur LoRA.')
        family=str(config.get('base_model_name_or_path') or meta.get('base_model','')).lower()
        if re.search(r'ace[-_ ]?step|yue2',family):
            raise ValueError(f'{path.name} ne cible pas ACE Music Flash.')
        groups={}
        for key in src.keys():
            name,side=_pair_key(key,stage)
            parts=groups.setdefault(name,{})
            if side in parts:
                raise ValueError('Clé LoRA en double : '+key)
            parts[side]=key
        if not groups:
            raise ValueError('Le LoRA est vide.')
        pairs={}
        for i,(name,parts) in enumerate(groups.items()):
            if i%8==0:
                check()
            weight=prefix+name+'.weight'
            if weight not in names or not {'A','B'}<=parts.keys():
                raise ValueError(f'LoRA {stage} · cible absente ou paire incomplète : {name}')
            shape=ck.get_slice(weight).get_shape()
            a,b=(src.get_tensor(parts[k]) for k in ('A','B'))
            if (a.ndim!=2 or b.ndim!=2 or a.shape[0]<1 or a.shape[0]!=b.shape[1]
                    or tuple(shape)!=(b.shape[0],a.shape[1])):
                raise ValueError(f'LoRA {stage} · dimensions incompatibles : {name}')
            if not all(t.dtype in (torch.float32,torch.bfloat16,torch.float16) and torch.isfinite(t).all() for t in (a,b)):
                raise ValueError(f'LoRA {stage} · poids invalides : {name}')
            alpha=config.get('lora_alpha',meta.get('alpha',meta.get('lora_alpha')))
            if 'alpha' in parts:
                scalar=src.get_tensor(parts['alpha'])
                if scalar.numel()!=1:
                    raise ValueError('Alpha LoRA invalide : '+name)
                alpha=scalar.item()
            rank=a.shape[0]
            factor=float(meta.get('lora_scale',1)) if alpha is None else float(alpha)/(
                math.sqrt(rank) if config.get('use_rslora') else rank)
            if not math.isfinite(factor*strength) or factor<=0:
                raise ValueError('Échelle LoRA invalide : '+name)
            pairs[name]=(a,b,factor*strength)
    log.info('ACE Music · LoRA %s · %s · force %.3g · %d projections',stage,path.name,strength,len(pairs))
    return pairs


def prepare(cfg,ck,check):
    result={}
    for stage in ('LM','DiT'):
        key='lora'+stage
        name=cfg.get(key)
        if stage=='LM' and cfg.get('lmComplete'):
            continue
        if not name or (stage=='DiT' and cfg['mode'] in ('plan','score')):
            continue
        strength=float(cfg.get(key+'Strength',1))
        if not 0<=strength<=2:
            raise ValueError(f'Force LoRA {stage} attendue entre 0 et 2.')
        if strength:
            result[stage]=_read(stage,_path(name),strength,ck,check)
    return result


class Projection(nn.Module):
    """Keep the original BF16 or ConvRot INT8 path intact."""
    def __init__(self,base,a,b,scale,device,dtype):
        super().__init__()
        self.base=base
        self.register_buffer('down',a.to(device=device,dtype=dtype))
        self.register_buffer('up',b.to(device=device,dtype=dtype))
        self.scale=scale

    def forward(self,x):
        return torch.add(self.base(x),F.linear(F.linear(x,self.down),self.up),alpha=self.scale)


def apply(model,pairs,device,dtype):
    for name,(a,b,scale) in pairs.items():
        base=model.get_submodule(name)
        model.set_submodule(name,Projection(base,a,b,scale,device,dtype))


@contextmanager
def original_for_reference(model,pairs):
    # The independent B tokenizer expects the unmodified LM and installs its own adapter.
    old={}
    try:
        for name in pairs:
            layer=model.get_submodule(name)
            old[name]=layer
            model.set_submodule(name,layer.base)
        yield
    finally:
        for name,layer in old.items():
            model.set_submodule(name,layer)
