"""SenCache policy transferred to GSFixer; preserves its custom cross blocks.

Source: vita-epfl/SenCache@3fb96a41511ede1e38f3555c863b1cb7cddfe567.
The published sensitivity file is NOT calibrated for GSFixer. Thresholds retain
the official scale, and are selected by compute count on an uncached trajectory.
"""
import hashlib
import inspect
import sys
import textwrap
import time

import numpy as np
import torch

SCALE = 1099.8181667894016
WEIGHTS_SHA256 = 'a288e4b925347f3761957403e08016b3d670af4eeea648d7a8a10f991648349e'


def load_sensitivities(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA256
    with np.load(path) as data:
        table = {k: data[k].copy() for k in ('timesteps', 'J_x_norm', 'J_t_norm')}
    assert all(v.shape == (50,) and np.isfinite(v).all() for v in table.values())
    assert (table['J_x_norm'] >= 0).all() and (table['J_t_norm'] >= 0).all()
    return table


def simulate(calibration, threshold, early=.005, max_skips=10):
    """Replay policy on uncached latents only: NOT a quality prediction."""
    times = calibration['timesteps']
    norms = calibration['delta_z_norm']
    jz, jt = calibration['J_z'], calibration['J_t']
    full, reference, skips = [], 0, 0
    for i, t in enumerate(times):
        error = jz[reference] * norms[i][reference] + jt[reference] * abs(t-times[reference])
        limit = early if i < round(len(times)*.2) else threshold
        calculate = i in (0, len(times)-1) or error >= limit*SCALE or skips >= max_skips
        full.append(calculate)
        if calculate:
            reference, skips = i, 0
        else:
            skips += 1
    return full


def choose_thresholds(calibration):
    """Match TeaCache 34/50 and 27/50 full passes without reading any RGB metric."""
    candidates = [.07]
    ts, dz = calibration['timesteps'], calibration['delta_z_norm']
    for i in range(round(len(ts)*.2), len(ts)-1):
        for j in range(i):
            error = calibration['J_z'][j]*dz[i][j] + calibration['J_t'][j]*abs(ts[i]-ts[j])
            candidates.append(float(np.nextafter(error/SCALE, np.inf)))
    candidates = sorted(set(candidates))
    counts = [(t, sum(simulate(calibration, t))) for t in candidates]
    selected = {}
    for tag, target in [('sen32', 34), ('sen46', 27)]:
        threshold, actual = min(counts, key=lambda p: (abs(p[1]-target), p[0]))
        selected[tag] = dict(main_threshold=threshold, early_threshold=.005,
                             max_consecutive_skips=10, target_full=target,
                             predicted_full_uncached_trajectory=actual)
    return dict(selected=selected, official_default_predicted_full=sum(simulate(calibration, .07)),
                rule='closest to 34/50 and 27/50 full passes; ties use smaller threshold; no RGB metrics',
                scope='single fixed training-camera trajectory; actual cached trajectory can change decisions')


class CacheState:
    def __init__(self, threshold, table, steps=50, early=.005, max_skips=10,
                 collect=False, timing=True):
        self.threshold, self.early, self.max_skips = threshold, early, max_skips
        self.steps, self.table = steps, table
        self.collect, self.timing = collect, timing
        self.calls = self.full = self.skips = 0
        self.z = self.t = self.jz = self.jt = None
        self.residual = self.encoder_residual = None
        self.events, self.decisions, self.latents, self.times = [], [], [], []
        self.first = self.last = None
        self.input_shape = None

    def begin(self, z, timestep):
        assert not torch.is_grad_enabled(), 'Inference only'
        assert self.calls < self.steps, 'New state required for every clip'
        if self.first is None:
            self.first = time.perf_counter()
            self.input_shape = list(z.shape)
            # GSFixer CFG is [uncond,cond], but z/t are duplicated. Source index0
            # is thus numerically equivalent here; text residuals cache BOTH.
            assert z.shape[0] == 2 and torch.equal(z[0], z[1])
            assert torch.equal(timestep[0], timestep[1])
        if self.timing:
            event = torch.cuda.Event(enable_timing=True); event.record()
            self.events.append([event, None])
        t = float(timestep[0].item())
        current = z[0]
        full, error, delta_z, delta_t = True, None, None, None
        limit = self.early if self.calls < round(self.steps*.2) else self.threshold
        if self.threshold > 0 and self.z is not None and 1 <= self.calls < self.steps-1:
            # Match official BF16 norm arithmetic and reference = LAST FULL call.
            delta_z = float(torch.norm(current-self.z).item())
            delta_t = abs(t-self.t)
            error = self.jz*delta_z + self.jt*delta_t
            assert np.isfinite(error)
            full = error >= limit*SCALE or self.skips >= self.max_skips
        if full:
            self.skips = 0
            if self.threshold > 0:
                self.z = current.detach().clone(); self.t = t
                k = int(np.argmin(np.abs(self.table['timesteps']-t)))
                self.jz = float(self.table['J_x_norm'][k]); self.jt = float(self.table['J_t_norm'][k])
        else:
            self.skips += 1
        if self.collect:
            self.latents.append(current.detach().clone()); self.times.append(t)
        self.decisions.append(dict(call=self.calls, timestep=t, full=full, error=error,
                                   raw_threshold=limit, delta_z=delta_z, delta_t=delta_t,
                                   consecutive_skips=self.skips))
        self.calls += 1; self.full += int(full)
        return full

    def end(self):
        if self.timing:
            event = torch.cuda.Event(enable_timing=True); event.record()
            self.events[-1][1] = event
        self.last = time.perf_counter()

    def calibration(self):
        assert self.collect and self.calls == self.steps and self.threshold == 0
        start = time.perf_counter()
        norms = [[0.]*self.steps for _ in range(self.steps)]
        for i in range(self.steps):
            for j in range(i):
                norms[i][j] = float(torch.norm(self.latents[i]-self.latents[j]).item())
        indices = [int(np.argmin(np.abs(self.table['timesteps']-t))) for t in self.times]
        result = dict(timesteps=self.times, delta_z_norm=norms,
                      J_z=[float(self.table['J_x_norm'][k]) for k in indices],
                      J_t=[float(self.table['J_t_norm'][k]) for k in indices],
                      elapsed_analysis=time.perf_counter()-start,
                      scope='latent-only compute-budget selection; no GT or output quality used')
        self.latents.clear()
        return result

    def summary(self):
        if self.timing: torch.cuda.synchronize()
        assert self.calls == self.steps
        assert self.decisions[0]['full'] and self.decisions[-1]['full']
        return dict(threshold=self.threshold, early_threshold=self.early, threshold_scale=SCALE,
                    max_consecutive_skips=self.max_skips, input_shape=self.input_shape,
                    scheduler_steps=self.steps, transformer_forward_calls=self.calls,
                    full_block_passes=self.full, reused_block_passes=self.calls-self.full,
                    full_pass_reduction=1-self.full/self.calls,
                    transformer_cuda_seconds=sum(a.elapsed_time(b) for a,b in self.events)/1000 if self.timing else None,
                    denoising_span_seconds=self.events[0][0].elapsed_time(self.events[-1][1])/1000 if self.timing else None,
                    denoising_host_dispatch_seconds=self.last-self.first, decisions=self.decisions)


def install(cls):
    """Patch before Accelerate hooks; retain full GSFixer block body verbatim."""
    assert not getattr(cls, '_n005_installed', False)
    source = textwrap.dedent(inspect.getsource(cls.forward))
    needle = '    # 2. Patch embedding'
    assert source.count(needle) == 1
    source = source.replace(needle, '    sencache_z = hidden_states\n'+needle)
    begin = source.index('    # 3. Transformer blocks')
    end = source.index('    hidden_states = self.norm_final(hidden_states)', begin)
    body = source[begin:end]
    replacement = '''    state = self._n005_cache
    full = state.begin(sencache_z, timestep)
    if full:
        if state.threshold > 0:
            initial_hidden = hidden_states.clone()
            initial_encoder = encoder_hidden_states.clone()
'''+textwrap.indent(body, '    ')+'''        if state.threshold > 0:
            state.residual = (hidden_states-initial_hidden).detach()
            state.encoder_residual = (encoder_hidden_states-initial_encoder).detach()
    else:
        assert state.residual is not None and state.encoder_residual is not None
        hidden_states = hidden_states + state.residual
        encoder_hidden_states = encoder_hidden_states + state.encoder_residual

'''
    source = source[:begin]+replacement+source[end:]
    needle = '    if not return_dict:'
    assert source.count(needle) == 1
    source = source.replace(needle, '    state.end()\n'+needle)
    namespace = dict(vars(sys.modules[cls.__module__]))
    exec(compile(source, '<gsfixer-sencache-preserved-cross-attention>', 'exec'), namespace)
    cls.forward = namespace['forward']; cls._n005_installed = True
    return source
