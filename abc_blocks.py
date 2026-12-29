"""Verify repeated ABC fragments with the full Flash LM, four positions at once."""
import torch
from torch.nn import functional as F
from studio_log import log

from . import music_graph

WIDTH = 4


class _Snapshots:
    """One independent history per *visit* to a DeltaNet layer, including loops."""
    def __init__(self, cache):
        state, tail = cache['state'], cache['tail']
        self.states = state.new_empty((WIDTH, *state.shape))
        self.tails = tail.new_empty((WIDTH, *tail.shape))

    def advance(self, mixed, state, query, key, value, beta, g):
        # mixed starts with the old convolution tail. Window zero is the
        # unmodified past, windows 1..WIDTH are the possible commits.
        windows = mixed.unfold(-1, self.tails.size(-1), 1)
        self.tails.copy_(windows[:, :, 1:].permute(2, 0, 1, 3))
        keys = F.normalize(key, dim=-1).float()
        queries = F.normalize(query, dim=-1).float() * query.size(-1)**-0.5
        decay = g.exp()
        outputs = []
        for i in range(WIDTH):
            k = keys[:, i, :, :, None]
            step = self.states[i]
            torch.mul(state, decay[:, i, :, None, None], out=step)
            delta = (value[:, i].float() - (step*k).sum(-2)) * beta[:, i, :, None].float()
            step.add_(k * delta.unsqueeze(-2))
            outputs.append((step*queries[:, i, :, :, None]).sum(-2))
            state = step
        return torch.stack(outputs, dim=1).to(value.dtype)


class _Group(music_graph.RecurrentGroup):
    def body(self):
        # No write to the live state or tail, including warm-up and capture.
        for layer, cache in self.blocks:
            layer(self.x, False, None, None, cache)


def _prepare(layers, caches, sample):
    work = [dict(c, snapshots=_Snapshots(c)) if 'tail' in c else dict(c) for c in caches]
    graphs = {}
    for i in range(0, len(layers), 4):
        group = _Group(layers[i:i+3], work[i:i+3], sample)
        group.capture(sample)
        graphs[i] = group
    return graphs, work


class _Verifier:
    def __init__(self, lm, layers, caches, freqs, attend, ids):
        self.lm, self.layers, self.caches = lm, layers, caches
        self.freqs, self.attend = freqs, attend
        self.graphs, self.work = music_graph.capture(layers, caches, lm.embed_tokens(ids), builder=_prepare)

    def attention(self, q, k, v, mask=None):
        # SDPA is_causal=True would align at the left edge, ignoring the
        # prefix. Expose precisely the prefix and earlier rows of this block.
        first = k.size(2) - q.size(2)
        return torch.cat([self.attend(q[:, :, i:i+1], k[:, :, :first+i+1],
                                     v[:, :, :first+i+1], False)
                          for i in range(q.size(2))], dim=1)

    def forward(self, ids, start):
        for c in self.work:
            if 'pos' in c:
                c['pos'] = start
        pos = tuple(f[start:start+WIDTH] for f in self.freqs)
        x = self.lm.hidden(self.lm.embed_tokens(ids), self.layers, self.work,
                           start, pos, self.graphs, attend=self.attention)
        return self.lm.norm(x)

    def validate(self, ids, start):
        # The regular one-token caches own the prefix. Scratch KV writes
        # after it are overwritten before reading, even on a failed check.
        scratch = [dict(c, state=c['state'].clone(), tail=c['tail'].clone())
                   if 'tail' in c else dict(c) for c in self.caches]
        rows = []
        for i in range(WIDTH):
            pos = tuple(f[start+i:start+i+1] for f in self.freqs)
            rows.append(self.lm.step(ids[:, i:i+1], self.layers, scratch, start+i, pos))
        reference = torch.cat(rows, dim=1).float()
        batched = self.forward(ids, start)
        # GEMV and GEMM can round differently. Also reject projections
        # which let future inputs influence the current row (e.g. joint scales).
        similarity = F.cosine_similarity(reference, batched.float(), dim=-1)
        if not (similarity >= .99).all().item():
            raise ValueError('écart avec la lecture unitaire')
        for i in range(1, WIDTH):
            changed = ids.clone()
            changed[:, i:] = (changed[:, i:] + 1) % self.lm.embed_tokens.num_embeddings
            if not torch.equal(self.forward(changed, start)[:, :i], batched[:, :i]):
                raise ValueError('projection non indépendante par position')

    def commit(self, start, count):
        # Keep addresses fixed for the original one-token CUDA graphs.
        for c, scratch in zip(self.caches, self.work):
            if 'tail' in c:
                snapshots = scratch['snapshots']
                c['state'].copy_(snapshots.states[count-1])
                c['tail'].copy_(snapshots.tails[count-1])
            else:
                c['pos'] = start + count


class Motifs:
    """The draft is only a guess. Every emitted ID comes from the original sampler."""
    def __init__(self):
        self.seen = {}
        self.indexed = 0
        self.verifier = None
        self.enabled = True
        self.blocks = self.emitted = 0
        self.minimum = 3

    def propose(self, history):
        n = len(history)
        # Store only occurrences that already have a continuation. Permit
        # overlap, e.g. a repeated rest or a sequence of identical bars.
        while self.indexed < n-1:
            self.indexed += 1
            j = self.indexed
            for size in range(3, min(12, j)+1):
                self.seen[tuple(history[j-size:j])] = j
        for size in range(min(n, 12), self.minimum-1, -1):
            end = self.seen.get(tuple(history[n-size:]))
            if end is not None:
                return [history[end + i % (n-end)] for i in range(WIDTH-1)]
        return None

    def stop(self, reason):
        self.enabled = False
        self.verifier = None
        self.seen.clear()
        log.info('ACE Music · abc · retour à un jeton par passe · %s', reason)

    def try_block(self, history, lm, layers, caches, freqs, attend, start,
                  head, recent, generator, sample):
        guess = self.propose(history)
        if guess is None:
            if len(history) >= 400 and self.blocks < 8:
                self.stop('motifs trop rares')
            return None
        index = len(history)
        saved = generator.get_state()
        try:
            ids = recent.new_tensor([[history[-1], *guess]])
            if self.verifier is None:
                self.verifier = _Verifier(lm, layers, caches, freqs, attend, ids)
                self.verifier.validate(ids, start)
                log.info('ACE Music · abc · motifs · %d positions · contrôle causal réussi', WIDTH)
            hidden = self.verifier.forward(ids, start)
            scores = F.linear(hidden, head)[0].float()
            # Preserve the sampler's one draw per position and the original
            # repetition penalty. Discard draws past the first disagreement.
            states = []
            for i, row in enumerate(scores.unbind()):
                choice = sample(row, index+i)
                recent[index+i:index+i+1].copy_(choice)
                if i < WIDTH-1:
                    states.append(generator.get_state())
            drawn = recent[index:index+WIDTH].tolist()
            count = next((i+1 for i, token in enumerate(guess) if token != drawn[i]), WIDTH)
            if count < WIDTH:
                generator.set_state(states[count-1])
        except (RuntimeError, ValueError, TypeError, AttributeError) as err:
            generator.set_state(saved)
            self.stop(str(err)[:160])
            return None
        # The disagreeing draw is the next real input. Its own KV/state
        # is deliberately not included in the committed prefix.
        self.verifier.commit(start, count)
        self.blocks += 1
        self.emitted += count
        if self.blocks % 32 == 0:
            # Decide from the accepted IDs, never from machine load or timers.
            if self.emitted < 1.5 * self.blocks:
                if self.minimum == 3:
                    self.minimum = 5
                else:
                    self.stop('trop peu de motifs confirmés')
        return drawn[:count]
