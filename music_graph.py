"""Replay only fixed-shape recurrent blocks. Leave dynamic KV attention eager."""
import torch


class RecurrentGroup:
    def __init__(self, layers, caches, sample):
        self.blocks = list(zip(layers, caches))
        self.x = torch.empty_like(sample)
        self.graph = None

    def body(self):
        for layer, cache in self.blocks:
            # DeltaNet updates state in place but allocates a fresh convolution
            # tail. Copy it back so the next replay reads the correct history.
            tail = cache['tail']
            layer(self.x, False, None, None, cache)
            tail.copy_(cache['tail'])
            cache['tail'] = tail

    def capture(self, sample):
        self.x.copy_(sample)
        for _ in range(2):
            self.body()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(capture_error_mode='thread_local')
        try:
            self.body()
        finally:
            graph.capture_end()
        self.graph = graph

    def replay(self, x):
        self.x.copy_(x)
        self.graph.replay()
        x.copy_(self.x)


def prepare(layers, caches, sample):
    if len(layers) % 4 or any((layer.layer_type == 'linear_attention') != (i % 4 != 3)
                              for i, layer in enumerate(layers)):
        raise ValueError('architecture LM incompatible')
    # Each visit to a repeated weight block needs its own recurrent state.
    # KV tensors are shared: the reference step overwrites the single trial
    # slot before reading it. Position counters remain independent.
    trial = [dict(c, state=c['state'].clone(), tail=c['tail'].clone())
             if 'tail' in c else dict(c) for c in caches]
    groups = {}
    for i in range(0, len(layers), 4):
        group = RecurrentGroup(layers[i:i+3], trial[i:i+3], sample)
        group.capture(sample)
        groups[i] = group
    for cache, src in zip(trial, caches):
        if 'tail' in cache:
            cache['tail'].copy_(src['tail'])
            cache['state'].copy_(src['state'])
    return groups, trial


def capture(layers, caches, sample, *, builder=None):
    with torch.cuda.device(sample.device):
        stream = torch.cuda.Stream(device=sample.device)
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(stream):
                return (builder or prepare)(layers, caches, sample)
        finally:
            stream.synchronize()


def matches(output, reference, trial, caches):
    if not torch.equal(output, reference):
        return False
    for cache, src in zip(trial, caches):
        if 'tail' in src:
            if not all(torch.equal(cache[k], src[k]) for k in ('tail', 'state')):
                return False
        elif cache['pos'] != src['pos']:
            return False
    return True
