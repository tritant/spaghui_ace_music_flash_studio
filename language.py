# Adapted 2026-12-23 from revision 908b255. GPL-3.0. See LICENSE for source and credits.
import math
import time
from studio_log import log
from . import music_graph
import re
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .layers import Qwen35Transformer, Qwen35Config, rotary_positions, attention


def tokenizer_from_json(data):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_str(data.decode("utf8"))
    tok.no_padding()
    tok.no_truncation()
    return tok

INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
MUSIC_START = 248077
VOCAB = MUSIC_START + 32768
STOPS = (248044, 248046)
THINK_END = 248069
FRAMES_PER_SECOND = 25


class StageSampling(NamedTuple):
    top_k: int
    top_p: float
    temperature: float
    penalty_window: int
    repetition_penalty: float


SAMPLING_DEFAULTS = {
    "plan": StageSampling(30, 0.9, 1.0, 0, 1.0),
    "abc": StageSampling(30, 0.9, 0.7, 100, 1.005),
    "music": StageSampling(100, 0.95, 1.0, 50, 1.2),
}


# Adapted for Insert from ACE Music V1 Flash v0.4.2, backend/pytorch/lm_transformers.py
# (ACE Music contributors, Apache-2.0, see LICENSE_ACE.txt).
def _insert_probabilities(scores, rows, history, recipe, order):
    """Keep the compact LM head, but sample in the full vocabulary's ID order."""
    k, p, temperature, window, penalty = recipe
    logits = scores.new_full((VOCAB,), -torch.inf)
    logits.index_copy_(0, rows, scores)
    if window and penalty != 1 and history:
        counts = {}
        for token in history[-window:]:
            counts[token] = counts.get(token, 0) + 1
        indices = torch.tensor(list(counts), dtype=torch.long, device=scores.device)
        # ACE computes powers in Python before rounding the factors to float32.
        factors = torch.tensor([float(penalty) ** n for n in counts.values()],
                               dtype=torch.float32, device=scores.device)
        values = logits[indices]
        logits[indices] = torch.where(values < 0, values * factors, values / factors)

    probs = torch.softmax(logits / max(float(temperature), 1e-5), dim=-1)
    limit = k if 0 < k < VOCAB else VOCAB
    if limit == VOCAB and p >= 1:
        return probs
    # Stable ties favour lower IDs. Both cuts use the original probability mass.
    values, indices = torch.sort(probs, descending=True, stable=True)
    keep = order < limit
    if p < 1:
        before = torch.cumsum(values, 0) - values
        keep = keep & ((before < p * values.sum()) | (order == 0))
    kept = values * keep
    result = torch.zeros_like(probs)
    result[indices] = kept / kept.sum()
    return result


class AceMusicFlashTokenizer:
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        self.tokenizer_data = {}
        for name in ("lm", "dit"):
            key = f"ace_{name}_tokenizer_json"
            data = tokenizer_data[key]
            if isinstance(data, str):
                data = torch.frombuffer(bytearray(data, "utf-8"), dtype=torch.uint8)
            self.tokenizer_data[key] = data
            setattr(self, name, tokenizer_from_json(data.cpu().numpy().tobytes()))

    def state_dict(self):
        return self.tokenizer_data.copy()

    def decode(self, ids, skip_special_tokens=True):
        return self.lm.decode(ids, skip_special_tokens=skip_special_tokens)

    def tokenize_with_weights(self, text, return_word_ids=False, lyrics="", duration=30.0, seed=0, plan="", use_abc=True, abc="",
                              sampling=None, loop_depth=2, **kwargs):
        use_abc = use_abc or bool(abc.strip())
        normalized = "\n".join(line.strip() for line in lyrics.splitlines())
        if not re.sub(r"\[[^\]]*\]", "", normalized).strip():
            normalized = "[Instrumental]"
        user = f"# Caption\n{text.strip()}\n\n# Lyric\n{normalized}\n"[:4096]
        chat = (f"<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n"
                f"<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}<|im_end|>\n<|im_start|>assistant\n")
        return dict(chat=chat, caption=text, lyrics=lyrics, duration=duration, seed=seed, plan=plan, use_abc=use_abc, abc=abc,
                    tokenizer=self, sampling=sampling or {}, loop_depth=loop_depth)


class _DecodeAttention:
    """Verify single-token KV views independently for each generation stage."""
    def __init__(self, stage):
        self.stage = stage
        self.checking = True
        self.enabled = True

    @staticmethod
    def grouped(q, k, v):
        # Fold the KV head into the batch axis. Each group of queries reads
        # its own KV head with stride zero instead of copying the whole past.
        # Keep query length 1 and the original order of all query heads.
        groups = k.size(1)
        repeat = q.size(1) // groups
        queries = q.reshape(groups, repeat, 1, q.size(-1))
        keys = k.transpose(0, 1).expand(-1, repeat, -1, -1)
        values = v.transpose(0, 1).expand(-1, repeat, -1, -1)
        out = F.scaled_dot_product_attention(queries, keys, values)
        return out.reshape(1, 1, -1)

    def __call__(self, q, k, v, mask=None):
        if (not self.enabled or mask or q.size(0) != 1 or q.size(2) != 1
                or k.size(1) >= q.size(1) or q.size(1) % k.size(1)):
            return attention(q, k, v, mask)
        try:
            result = self.grouped(q, k, v)
        except (RuntimeError, ValueError, TypeError) as err:
            self.enabled = False
            log.warning('ACE Music · %s · attention standard · %s', self.stage, str(err)[:160])
        if not self.enabled:
            return attention(q, k, v, mask)
        if self.checking:
            reference = attention(q, k, v, mask)
            if not torch.equal(result, reference):
                self.enabled = False
                log.warning('ACE Music · %s · écart sur le cache KV · attention standard',self.stage)
            return reference
        return result


class _MusicRepeatGuard:
    """Hold back the open run before a preview, checkpoint or LM restart.

    Match the thresholds and resampling policy of ACE Music V1 Flash
    (acemusic/lm/stages.py, d1842dc). The saved prefix is immutable.
    """
    retries = 3

    def __init__(self, sampling, resumed):
        self.limit = (16 if sampling.repetition_penalty > 1 and sampling.penalty_window > 0
                      else 10 * FRAMES_PER_SECOND)
        self.resumed = resumed
        self.history = []  # new LM IDs, including those kept through a restart
        self.run = self.saved = 0
        self.next_save = 250

    def stalled(self):
        ids = self.history
        self.run = self.run + 1 if self.run and ids[-1] == ids[-2] else 1
        if self.run < self.limit:
            return False
        del ids[-self.run:]
        self.run = 0
        return True

    def save(self, lm, count):
        if count > self.saved and hasattr(lm, 'save_prefix'):
            lm.save_prefix([v - MUSIC_START for v in self.history[:count]])
            self.saved = count


class FlashLM(Qwen35Transformer):
    def __init__(self, dtype, device, ops):
        super().__init__(Qwen35Config(vocab_size=VOCAB), device, dtype, ops)
        self.projection = ops.Linear(2048, 2048, bias=False, device=device, dtype=dtype)
        self.initial_state = ops.Embedding(24576, 2048, device=device, dtype=dtype)
        self.scale = nn.Parameter(torch.empty(2048, device=device, dtype=dtype))
        self.decay = nn.Parameter(torch.empty_like(self.scale))

    def step(self, ids, layers, caches, start, freqs, graphs=None, attend=attention):
        x=self.embed_tokens(ids)
        x=self.hidden(x,layers,caches,start,freqs,graphs,attend=attend)
        return self.norm(x[:,-1:])

    def hidden(self,x,layers,caches,start,freqs,graphs=None,check=None,attend=attention):
        positions=torch.arange(start,start+x.size(1),device=x.device)[None]
        if x.size(0)==2:
            from .guidance import paired_attention
            gap=caches[0]['gap']
            positions=torch.cat((positions,positions-gap))
            attend=paired_attention(gap,attend)
        elif x.size(0)==4 and 'cover_batch' in caches[0]:
            batch=caches[0]['cover_batch']
            positions=positions-batch.offsets
            attend=batch.attention(attend)
        initial=self.initial_state(positions)
        for i,(layer,cache) in enumerate(zip(layers,caches)):
            if check and i%4==0:
                check()
            if 8<=i<len(layers)-8 and i%8==0:
                if i==8:
                    write=self.projection(x)*self.scale
                    anchor=write.float()
                    norm=anchor.square().sum(-1,keepdim=True)+1e-6
                value=((initial if i==8 else x)*self.decay).float()
                x=(value-(value*anchor).sum(-1,keepdim=True)/norm*anchor).to(x.dtype)+write
            if graphs is None or i%4==3:
                layer(x,x.size(1)>1,freqs,attend,cache)
            elif i%4==0:
                graphs[i].replay(x)
        return x

    def generate_stage(self, prefix, limit, stage, seed, device, dtype, tokenizer, sampling=None, loop_depth=2, plain=None, gain=1., protect_lyrics=False, guard=None, *, text_history=0, insert_no_end=False, insert_context=None, cover_batch=None):
        music = stage == "music"
        abc = stage == "abc"
        if abc:
            abc_start=time.perf_counter()
        k, p, temperature, window, penalty = sampling or SAMPLING_DEFAULTS[stage]
        k = k if k > 0 else VOCAB
        p = p if p > 0 else 1.0
        layers = list(self.layers[:8]) + list(self.layers[8:16]) * loop_depth + list(self.layers[16:])
        capacity = min(len(prefix) + limit, self.initial_state.num_embeddings)

        history=guard.history if guard else []
        offset=guard.resumed+len(history) if guard else 0
        if len(prefix)+limit>capacity and stage=="music":
            raise ValueError("Partition ou paroles trop longues pour cette durée (24576 tokens).")
        if len(prefix)>=capacity:
            raise ValueError("Prompt trop long.")
        caches=[dict(capacity=capacity) for _ in layers]
        freqs=rotary_positions(capacity,device)
        generator=torch.Generator(device=device).manual_seed(seed)
        ids=torch.tensor([prefix],device=device)
        rows=torch.cat((ids.new_tensor(STOPS),torch.arange(MUSIC_START,VOCAB,device=device))) if music else None
        head=self.embed_tokens(rows) if music else self.embed_tokens.weight
        if abc:
            head=head[:STOPS[0]]
        start=0
        limit=min(limit,capacity-len(prefix))
        # ABC and music use the same recurrent stack. Capture only that stack,
        # with fresh state for each stage; heads and sampling stay eager.
        use_graphs = ((music or abc) and limit>=250 and ids.is_cuda and
                      getattr(self,'music_graphs_enabled',True))
        graphs=trial=None
        # Keep indices relative to the stage's head on the device. ABC uses
        # vocabulary IDs directly, whereas music uses the restricted head.
        # ABC sampling already stays on-device. Reuse its penalty buffer to
        # read completed IDs once per progress interval, even with no penalty.
        abc_fast = abc and use_graphs and plain is None
        # Sharing KV storage is independent of speculative ABC decoding.
        decode_attention = _DecodeAttention(stage) if use_graphs else None
        progress_interval = 10
        read_size = progress_interval if abc_fast else 1
        inserting = music and insert_context is not None
        if inserting:
            # offset counts all music in the prefix, including any suffix read
            # first. After a retry, take only retained IDs from the new prefix.
            insert_history = prefix[len(prefix) - offset + insert_context:]
            insert_order = torch.arange(VOCAB, device=device)
            insert_recipe = sampling or SAMPLING_DEFAULTS["music"]
        penalize = not inserting and window and penalty != 1.
        # A resumed or recovered render retains the stage's own penalty
        # window. Convert its tail to indices in the restricted music head.
        carry=min(offset,window) if penalize else 0
        recent=ids.new_empty(limit+carry) if penalize or abc_fast else None
        if carry:
            recent[:carry].copy_(ids[0,-carry:]-MUSIC_START+len(STOPS))
        paired=plain is not None
        if paired:
            from .guidance import pair,bounded_reference
            gap=len(prefix)-len(plain)
            other=[dict(capacity=capacity-gap) for _ in layers]
            base_ids=torch.tensor([plain],device=device)
            base_hidden=self.step(base_ids,layers,other,0,tuple(f[:len(plain)] for f in freqs))
        # Only Composer supplies retained plan/ABC tokens. Keep their penalty
        # history separate from the output buffer used by speculative reads.
        retained=ids[0,-min(window,text_history):] if text_history and penalize else None
        def sample(logits,index):
            if penalize and (index or retained is not None):
                previous=recent[max(0,index-window):index]
                if retained is not None and index<window:
                    previous=torch.cat((retained[index-window:],previous))
                counts=torch.zeros_like(logits).scatter_add_(0,previous,torch.ones_like(previous,dtype=torch.float))
                scale=penalty**counts
                logits=torch.where(logits<0,logits*scale,logits/scale)
            if temperature>0:
                probs=(logits/temperature).softmax(-1)
                vals,order=probs.topk(min(k,len(probs)))
                vals.masked_fill_(vals.cumsum(0)-vals>=p,0)
                choice=order[torch.multinomial(vals,1,generator=generator)]
            else:
                choice=logits.argmax().view(1)
            return choice

        def consume(batch):
            nonlocal clock
            for offset, token in enumerate(batch):
                if offset and len(history)%progress_interval==0:
                    self.progress(stage,len(history),limit)
                if token in STOPS:
                    return True
                history.append(token)
                if len(history)%250==0:
                    elapsed=time.perf_counter()-clock
                    log.info('ACE Music · abc · %d jetons · %.2f jetons/s',len(history),250/max(elapsed,1e-6))
                    clock=time.perf_counter()
                if "</abc>" in tokenizer.decode(history[-8:],skip_special_tokens=False):
                    return True
            return False

        stage_start=clock=time.perf_counter()
        motifs=None
        for index in range(limit):
            # A verified block can have advanced history by up to four IDs.
            if abc_fast and index<len(history):
                continue
            if index%progress_interval==0:
                self.progress(stage,offset+index,offset+limit)
            if abc_fast:
                if index==80 and graphs and trial is None and getattr(self,'abc_motifs',True):
                    from .abc_blocks import Motifs, WIDTH
                    motifs=Motifs()
                if motifs is not None and motifs.enabled and index+WIDTH<=limit:
                    batch=motifs.try_block(history,self,layers,caches,freqs,decode_attention,
                                           start,head,recent,generator,sample)
                    if batch:
                        start+=len(batch)
                        if consume(batch):
                            motifs.emitted-=index+len(batch)-len(history)
                            break
                        ids=recent[len(history)-1:len(history)].view(1,1)
                        continue
            end=start+ids.size(1)
            pos=tuple(f[start:end] for f in freqs)
            if paired and index:
                # The two contexts have different lengths and rotary positions.
                pos=tuple(torch.stack((f[start:end],f[start-gap:end-gap]))[:,None] for f in freqs)
            elif cover_batch is not None and index:
                pos=cover_batch.rotary(freqs,start,end)
            if use_graphs and index==3:
                try:
                    graphs,trial=music_graph.capture(layers,caches,self.embed_tokens(ids))
                except (RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError) as err:
                    log.warning('ACE Music · %s · CUDA Graphs indisponibles · mode standard · %s',stage,str(err)[:240])
            if trial is not None:
                # Compare two consecutive steps, including the convolution history,
                # before switching. Sample once, outside capture, with the original RNG.
                try:
                    fast=self.step(ids,layers,trial,start,pos,graphs)
                except RuntimeError as err:
                    log.warning('ACE Music · %s · CUDA Graphs · retour au mode standard · %s',stage,str(err)[:240])
                    graphs=trial=None
                h=self.step(ids,layers,caches,start,pos)
                if trial is not None:
                    if not music_graph.matches(fast,h,trial,caches):
                        log.warning('ACE Music · %s · CUDA Graphs · écart détecté, mode standard',stage)
                        graphs=trial=None
                    elif index==4:
                        caches,trial=trial,None
                        log.info('ACE Music · %s · CUDA Graphs · %d groupes · %d blocs · 2 pas vérifiés',
                                 stage,len(graphs),3*len(graphs))
                    del fast
            elif decode_attention is not None and index and decode_attention.enabled:
                # Steps 1 and 2 compare every full-attention block. The
                # subsequent graph trial still uses the original attention.
                h=self.step(ids,layers,caches,start,pos,graphs,attend=decode_attention)
                if index==2 and decode_attention.enabled:
                    decode_attention.checking=False
                    log.info('ACE Music · %s · cache KV partagé · 2 pas vérifiés',stage)
            else:
                h=self.step(ids,layers,caches,start,pos,graphs) if graphs else self.step(ids,layers,caches,start,pos)
            start=end
            if cover_batch is not None:
                if index==0:
                    h=cover_batch.prefill(self,h,layers,caches,freqs,limit)
                logits=cover_batch.mix(F.linear(h,head).float().flatten(1))
            elif paired:
                if index==0:
                    pair(caches,other,gap)
                    h=torch.cat((h,base_hidden))
                    del base_hidden,base_ids,other
                guided,baseline=F.linear(h,head).float().flatten(1).unbind()
                logits=(bounded_reference(baseline,guided,gain) if protect_lyrics
                        else baseline+gain*(guided-baseline))
            else:
                logits=F.linear(h,head).flatten().float()
            if music and insert_no_end:
                # The restricted music head starts with the two end IDs.
                # Mask before top-k / top-p, retaining the usual ID offsets.
                logits[:len(STOPS)]=-torch.inf
            if inserting:
                probs = _insert_probabilities(logits, rows, insert_history, insert_recipe, insert_order)
                ids = torch.multinomial(probs, 1, generator=generator).view(1, 1)
            else:
                choice=sample(logits,carry+index)
                ids=(rows[choice] if music else choice).view(1,1)
            if recent is not None:
                recent[carry+index:carry+index+1].copy_(choice)
            if abc:
                # Decode in order, even if the closing tag crosses two reads.
                # Any unused suffix belongs only to this stage (private RNG
                # and caches). Never pass it on to the audio generator.
                if (motifs is None or not motifs.enabled) and (index+1)%read_size and index+1<limit:
                    continue
                batch = recent[len(history):index+1].tolist() if abc_fast else (ids.item(),)
                if consume(batch):
                    break
                continue
            token=ids.item()
            if token in STOPS:
                break
            if inserting:
                insert_history.append(token)
            if paired:
                ids=ids.expand(2,1)
            elif cover_batch is not None:
                ids=ids.expand(4,1)
            history.append(token)
            if guard:
                if guard.stalled():
                    return None  # free this attempt's KV and recurrent caches before re-prefill
                if len(history)-guard.run>=guard.next_save:
                    saving=time.perf_counter()
                    guard.save(self,guard.next_save)
                    guard.next_save+=250
                    pause=time.perf_counter()-saving
                    stage_start+=pause
                    clock+=pause
            if music and (index+1)%250==0:
                elapsed=time.perf_counter()-clock
                log.info('ACE Music · music · %d/%d · %.2f codes/s · %.2f× temps réel',
                         offset+index+1,offset+limit,250/max(elapsed,1e-6),10/max(elapsed,1e-6))
                if not guard and hasattr(self,'save_prefix'):
                    saving=time.perf_counter()
                    self.save_prefix([v-MUSIC_START for v in history])
                    stage_start+=time.perf_counter()-saving
                clock=time.perf_counter()
            if stage=="plan" and token==THINK_END:
                break
        if abc:
            elapsed=time.perf_counter()-abc_start
            log.info('ACE Music · Partition ABC · %d jetons · %.2f s · %.2f jetons/s · %s',
                     len(history),elapsed,len(history)/max(elapsed,1e-6),
                     'CUDA Graphs' if graphs and trial is None else 'standard')
            if motifs is not None:
                log.info('ACE Music · abc · motifs · %d blocs · %d jetons retenus · %.2f jetons/bloc',
                         motifs.blocks,motifs.emitted,motifs.emitted/max(1,motifs.blocks))
            elif abc_fast:
                log.info('ACE Music · abc · lecture par %d · cache KV %s',read_size,
                         'partagé' if decode_attention.enabled and not decode_attention.checking else 'standard')
        if music:
            elapsed=time.perf_counter()-stage_start
            generated=len(history)-(offset-guard.resumed if guard else 0)
            log.info('ACE Music · Codes musicaux · %d codes · %.2f s · %.2f codes/s · hors sauvegardes et aperçu',
                     generated,elapsed,generated/max(elapsed,1e-6))
        return [v-MUSIC_START for v in history] if music else history


class Stages:
    def _run_stage(self, tokens, prefix, stage, limit, seed, sampling=None):
        device = torch.device(self.execution_device)
        dtype = self.dtype
        tokenizer = tokens["tokenizer"].lm
        # Insert retains the original encoded text prefix separately from the
        # music IDs. The rotated suffix belongs to the prompt, not history.
        insert_state = stage=="music" and "insert_prompt_ids" in tokens
        ids = list(tokens["insert_prompt_ids"]) if insert_state else tokenizer.encode(prefix, add_special_tokens=False).ids
        plain,gain,protect=None,1.,False
        if stage=="music":
            earlier=list(tokens["insert_history_ids"]) if insert_state else [MUSIC_START+x for x in self.prefix]
            limit-=len(earlier)
            if tokens.get('reference_codes'):
                from .guidance import prompts
                gain=tokens['reference_gain']
                protect=tokens.get('protect_lyrics',False)
                if gain!=1. or protect:
                    plain=ids+earlier
                ids=prompts(tokens,prefix,tokenizer,tokens['reference_codes'])
                if len(ids)+len(earlier)+limit>self.lm.initial_state.num_embeddings:
                    raise ValueError('Contexte Flash dépassé. Raccourcis l’extrait d’influence ou la partition.')
            ids.extend(earlier)
        sampling = sampling or tokens.get("sampling", {}).get(stage)
        depth=tokens.get("loop_depth",2)
        # Match the Flash repeat guard for newly sampled music, including sections.
        if stage!="music" or ("cover_fields" not in tokens and not tokens.get("compose_render") and not tokens.get("flash_edit")):
            return self.lm.generate_stage(ids,limit,stage,seed % (2**64),device,dtype,tokenizer,sampling,depth,plain,gain,protect)

        label='Édition' if tokens.get('flash_edit') else 'Cover' if 'cover_fields' in tokens else 'Composer'
        guard=_MusicRepeatGuard(sampling or SAMPLING_DEFAULTS["music"],len(earlier))
        insert_context=tokens.get('insert_context')
        # A premature end retries the same insertion. ACE carries the number
        # of stalled-run recoveries into both the seed and the retry budget.
        recovered=tokens['insert_recoveries'] if insert_context is not None else 0
        for attempt in range(recovered,guard.retries+1):
            tail=guard.history
            # Rebuild both the guided and the plain prompt from the same
            # confirmed tokens. Never include a stalled run in either one.
            result=self.lm.generate_stage(ids+tail,limit-len(tail),stage,(seed+attempt) % (2**64),
                                          device,dtype,tokenizer,sampling,depth,
                                          plain+tail if plain is not None else None,gain,protect,guard,
                                          insert_no_end=tokens.get('insert_no_end',False),
                                          insert_context=insert_context)
            if result is not None:
                if insert_context is not None:
                    tokens['insert_recoveries']=attempt
                return result
            count=guard.resumed+len(tail)
            log.warning('ACE Music · %s · %d codes identiques consécutifs après %d codes',label,guard.limit,count)
            self.lm.progress('')  # check cancellation before any further work
            guard.save(self.lm,len(tail))
            if attempt==guard.retries:
                message='Cover interrompu' if label=='Cover' else 'Composition interrompue'
                raise RuntimeError(f'{message} après trois reprises du même passage répétitif. Essaie une autre seed.')
            self.lm.progress(f'{label} · reprise après {count} codes · {attempt+1}/{guard.retries}')

    def _plan(self, tokens):
        plan = tokens["plan"].strip()
        chat = tokens["chat"]
        duration = tokens["duration"]
        tok = tokens["tokenizer"]

        def parse_plan(text):
            meta = yaml.safe_load(text.removeprefix("<think>").removesuffix("</think>").strip())
            if not isinstance(meta, dict):
                raise ValueError("Expected a YAML mapping in the ACE Music Flash plan")
            return meta

        if not plan and tokens.get('cover_fields'):
            from .cover import literal,next_prefix
            expected=tokens['cover_fields']
            initial='<think>\nbpm: '+literal(expected['bpm'])+'\n' if 'bpm' in expected else ''
            for attempt in range(5):
                seed=tokens['seed']+attempt*1_000_003
                prefix=initial
                try:
                    for _ in range(len(expected)+1):
                        suffix=self._run_stage(tokens,chat+prefix,'plan',1024,seed)
                        plan=prefix+tok.lm.decode(suffix,skip_special_tokens=False)
                        if not plan.endswith('</think>'):
                            raise ValueError('Plan Flash incomplet.')
                        corrected=next_prefix(plan,expected)
                        if corrected is None:
                            return plan,parse_plan(plan)
                        prefix=corrected
                    raise ValueError('Flash ne respecte pas les paramètres du cover.')
                except (ValueError,yaml.YAMLError):
                    if attempt==4: raise
        duration_line = f"duration: {duration:.15g}"
        if plan:
            body = plan.removeprefix("<think>").removesuffix("</think>").strip()
            if duration>0:
                body = re.sub(r"(?m)^duration:.*$", duration_line, body) if re.search(r"(?m)^duration:", body) else f"{body}\n{duration_line}"
            plan = f"<think>\n{body}\n</think>"
            meta = parse_plan(plan)
        else:
            for attempt in range(5):
                seed = tokens["seed"] + attempt * 1_000_003
                plan = tok.lm.decode(self._run_stage(tokens, chat, "plan", 1024, seed), skip_special_tokens=False)
                field = re.search(r"(?m)^duration:.*$", plan)
                if duration>0 and plan.endswith("</think>") and (field is None or field[0] != duration_line):
                    boundary = field or re.search(r"(?m)^(keyscale|language|timesignature):|</think>", plan)
                    partial = plan[:boundary.start()] + duration_line + "\n"
                    plan = partial + tok.lm.decode(self._run_stage(tokens, chat + partial, "plan", 1024, seed), skip_special_tokens=False)
                try:
                    if not plan.endswith("</think>"):
                        raise ValueError("ACE Music Flash did not finish the plan")
                    meta = parse_plan(plan)
                    break
                except (ValueError, yaml.YAMLError):
                    if attempt == 4:
                        raise
        return plan, meta

    def _abc(self, tokens, plan, limit, sampling=None):
        prefix = tokens["chat"] + plan + "\n<abc>\n"
        ids = self._run_stage(tokens, prefix, "abc", limit, tokens["seed"], sampling)
        score = tokens["tokenizer"].decode(ids, skip_special_tokens=False)
        if "</abc>" in score:
            return score.split("</abc>", 1)[0]
        # Keep complete bars when the score hit its token limit.
        header = re.search(r"(?m)^K:[^\n]*\n", score)
        bar = score.rfind("|")
        return score[:bar + 1] + "\n" if header and bar >= header.end() else ""


    def conditions(self,tokens,meta):
        duration=tokens["duration"]
        lyrics = tokens["lyrics"]
        words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
        language = str(meta.get("language") or "").split(",")[0].strip() if words else "zxx"
        if words and language.lower() in ("", "unknown", "und", "zxx", "none", "null", "n/a"):
            language = "en"
        caption = meta.get("caption")
        if not isinstance(caption, str) or caption.strip().lower() in ("", "n/a", "none", "null"):
            caption = tokens["caption"]
        meter = str(meta.get("timesignature") or "N/A").replace("time signature", "").strip()
        prompt = (f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n"
                  f"- bpm: {meta.get('bpm') or 'N/A'}\n- timesignature: {meter}\n- keyscale: {meta.get('keyscale') or 'N/A'}\n"
                  f"- duration: {math.ceil(duration)} seconds\n<|endoftext|>\n")
        lyric = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"


        return prompt,lyric
