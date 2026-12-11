"""TeaCache adaptation for GSFixer's cross-attention CogVideoX (inference only).

Decision polynomial: official ali-vilab/TeaCache, CogVideoX-5b-I2V.
Original cross-attention block body is retained verbatim. No class-global cache.
"""
import inspect
import sys
import textwrap
import time
import torch

COEFFICIENTS = [-1538.80483, 843.202495, -134.363087, 7.97131516, -0.0523162339]

class CacheState:
    def __init__(self, threshold, steps=50):
        self.threshold = threshold
        self.steps = steps
        self.calls = self.full = 0
        self.accumulated = 0.0
        self.previous = self.residual = self.encoder_residual = None
        self.events = []
        self.decisions = []
        self.first = self.last = None

    def begin(self, emb):
        assert not torch.is_grad_enabled(), 'Inference cache must never affect training'
        assert self.calls < self.steps, 'Reset cache at every trajectory'
        if self.first is None: self.first = time.perf_counter()
        event = torch.cuda.Event(enable_timing=True); event.record()
        self.events.append([event, None])
        full = True
        ratio = None
        if self.threshold > 0:
            if self.calls in (0, self.steps-1):
                self.accumulated = 0.0
            else:
                ratio = float(((emb-self.previous).abs().mean()/self.previous.abs().mean()).item())
                value = COEFFICIENTS[0]
                for c in COEFFICIENTS[1:]: value = value*ratio+c
                self.accumulated += value
                full = self.accumulated >= self.threshold
                if full: self.accumulated = 0.0
            self.previous = emb.detach().clone()
        self.decisions.append(dict(call=self.calls, full=full, relative_embedding_change=ratio, accumulated=self.accumulated))
        self.calls += 1
        self.full += int(full)
        return full

    def end(self):
        event = torch.cuda.Event(enable_timing=True); event.record()
        self.events[-1][1] = event
        self.last = time.perf_counter()

    def summary(self):
        torch.cuda.synchronize()
        assert self.calls == self.steps
        assert self.decisions[0]['full'] and self.decisions[-1]['full']
        return dict(threshold=self.threshold, scheduler_steps=self.steps, transformer_forward_calls=self.calls,
                    full_block_passes=self.full, reused_block_passes=self.calls-self.full,
                    full_pass_reduction=1-self.full/self.calls,
                    transformer_cuda_seconds=sum(a.elapsed_time(b) for a,b in self.events)/1000,
                    denoising_span_seconds=self.events[0][0].elapsed_time(self.events[-1][1])/1000,
                    denoising_host_dispatch_seconds=self.last-self.first, decisions=self.decisions)

def install(cls):
    """Install before Accelerate offload hooks are attached by pipeline setup."""
    assert not getattr(cls, '_n005_installed', False)
    source = textwrap.dedent(inspect.getsource(cls.forward))
    begin = source.index('    # 3. Transformer blocks')
    end = source.index('    hidden_states = self.norm_final(hidden_states)', begin)
    body = source[begin:end]
    replacement = '''    state = self._n005_cache
    full = state.begin(emb)
    if full:
        if state.threshold > 0:
            initial_hidden = hidden_states.clone()
            initial_encoder = encoder_hidden_states.clone()
'''+textwrap.indent(body, '    ')+'''        if state.threshold > 0:
            state.residual = hidden_states - initial_hidden
            state.encoder_residual = encoder_hidden_states - initial_encoder
    else:
        hidden_states = hidden_states + state.residual
        encoder_hidden_states = encoder_hidden_states + state.encoder_residual

'''
    source = source[:begin]+replacement+source[end:]
    needle = '    if not return_dict:'
    assert source.count(needle)==1
    source = source.replace(needle, '    state.end()\n'+needle)
    namespace = dict(vars(sys.modules[cls.__module__]))
    exec(compile(source, '<gsfixer-teacache-preserved-cross-attention>', 'exec'), namespace)
    cls.forward = namespace['forward']
    cls._n005_installed = True
    return source
