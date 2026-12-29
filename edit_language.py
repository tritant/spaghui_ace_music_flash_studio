"""Language for Flash edit conditions. v0.4.1 acemusic/lm/conditions.py, Apache-2.0.
Classifier adapted from py3langid 0.3.0 (BSD-3-Clause, see LICENSE_py3langid.txt).
Modified 2026-12-26 to ship Flash's 50-language subset as data-only NumPy arrays.
"""
from functools import lru_cache
from pathlib import Path
import re
import numpy as np


@lru_cache(maxsize=1)
def _classifier():
    with np.load(Path(__file__).with_name('langid_flash.npz'),allow_pickle=False) as data:
        edges=data['edges']
        out=data['outputs']
        matches={int(i):out[a:b] for i,a,b in zip(data['ids'],edges,edges[1:])}
        return data['labels'],data['pc'],data['ptc'],data['moves'],matches


def dit_language(planned,lyrics):
    words=re.sub(r'\[[^\]]*\]',' ',lyrics or '').strip()
    if not words:
        return 'zxx'
    first=str(planned or '').split(',')[0].strip()
    if first and first not in ('unknown','und','zxx','None','none','null','N/A'):
        return first
    labels,prior,features,moves,matches=_classifier()
    counts=np.zeros(features.shape[0],dtype=np.uint16)
    state=0
    for byte in words.encode('utf8',errors='surrogatepass'):
        state=int(moves[(state<<8)+byte])
        for ix in matches.get(state,()):
            counts[ix]+=1
    scores=counts @ features + prior
    with np.errstate(over='ignore'):
        probabilities=1/np.exp(scores[None,:]-scores[:,None]).sum(1)
    return str(labels[np.argmax(probabilities)])
