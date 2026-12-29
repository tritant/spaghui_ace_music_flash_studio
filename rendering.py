"""Render controls shared by Cover and Composer, including interrupted jobs."""

LABELS={'cover':'Cover','compose':'Composer'}


def origin(cfg):
    mode=cfg.get('mode')
    if mode!='resume':
        return mode
    return cfg.get('resumeKind') or ('compose' if cfg.get('composerResume') else
                                    'cover' if cfg.get('coverFormat') else 'retake')


def edit_settings(cfg):
    """Only a choice saved in the dedicated edit controls overrides Midpoint."""
    method=cfg.get('editSolver','midpoint')
    if method not in ('midpoint','ab3','euler'):
        raise ValueError('Solveur Flash incorrect.')
    steps=cfg.get('editSteps',15 if method=='ab3' else 16)
    if type(steps) not in (int,float) or not 1<=steps<=100 or int(steps)!=steps:
        raise ValueError('Choisis un nombre entier de pas DiT de 1 à 100.')
    # New edits can come straight from the graph without ever opening the UI.
    # Do not migrate existing interrupted jobs, which use their own settings.
    cfg.pop('solver',None)
    cfg.pop('steps',None)
    cfg.update(editSolver=method,editSteps=int(steps))
    return method,int(steps)


def render_settings(cfg):
    """Freeze only the active renderer's settings for this launch and its history."""
    kind=origin(cfg)
    if kind not in LABELS:
        return
    # Fresh jobs get Midpoint even for older workflows. Interrupted jobs
    # retain the solver and interval count used for their existing preview.
    legacy=cfg['mode']=='resume' and kind+'Solver' not in cfg
    method=cfg.get('solver','ab3') if legacy else cfg.get(kind+'Solver','midpoint')
    if method not in ('midpoint','ab3','euler'):
        raise ValueError(f'Solveur incorrect dans {LABELS[kind]}.')
    steps=cfg.get('steps',15) if legacy else cfg.get(kind+'Steps',15 if method=='ab3' else 16)
    if type(steps) not in (int,float) or not 1<=steps<=100 or int(steps)!=steps:
        raise ValueError('Choisis un nombre entier de pas DiT de 1 à 100.')
    amount=cfg.get(kind+'HissyPercent',100)
    if type(amount) is not int or not 1<=amount<=100:
        raise ValueError('Intensité Hissyfilter attendue entre 1 et 100 %.')
    cfg[kind+'Solver']=method
    cfg[kind+'Steps']=int(steps)
    cfg[kind+'Hissy']=cfg.get(kind+'Hissy') is True
    cfg[kind+'HissyPercent']=amount
