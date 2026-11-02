"""Feature-visualization "dreams" for renderer neurons (#8): audio made from scratch to switch one neuron on hard.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ace/feature_dreams.py
    modal volume get --force ace-neuron-runs feature_dreams runs/

The method is image feature visualization (Olah et al. 2017) moved to the turbo renderer. One saved plan is held
fixed (caption and audio codes, captured from the decoder's inputs during a normal render). What changes is the
song itself, in the renderer's compressed form: 250 frames x 64 numbers for 10 s. Each optimisation step:

  1. jitter the song (circular time shift of up to 10 frames, small gain change), so only patterns that survive
     being moved can win;
  2. add noise as if at denoising step t, with ACE's own formula xt = t * noise + (1 - t) * clean;
  3. run the decoder once and read the unit at layer 12 (input to the MLP's down projection, averaged over time);
  4. nudge the song to raise that reading, minus two penalties: leaving the range a real song occupies, and
     jumping from frame to frame more than a real song does.

The song is stored as `mu + sd * u`, with mu and sd each channel's mean and spread in the untouched render, so
one step size suits every channel. A unit is a weight over the layer's 6,144 neurons: one neuron, one neuron with
its sign flipped (the negative pole), a sum of two (a group), or nothing at all (the control, which shows what
the penalties alone produce).
"""
import json
import os
import random
import time

import modal

from modal_smoke import GPU, VOLS, image, log, runs
from renderer_sweep import LAYER, OUT as SWEEP_OUT, Renderer

app = modal.App("ace-feature-dreams", image=image.add_local_python_source("modal_smoke", "renderer_sweep"))

OUT = "/runs/feature_dreams"
PLAN = "lofi_piano"
_rest = [i for i in range(6144) if i not in (5455, 2732)]
RAND_A, RAND_B = random.Random(8).sample(_rest, 2)
UNITS = {
    "control": {},
    "n5455+": {5455: 1.0},
    "n5455-": {5455: -1.0},
    "n2732+": {2732: 1.0},
    "pair_5455+2732": {5455: 1.0, 2732: 1.0},
    f"n{RAND_A}+": {RAND_A: 1.0},
    f"n{RAND_B}+": {RAND_B: 1.0},
}
TIMESTEPS = {"early": 0.9, "mid": 0.5}
STARTS = ("noise", "song")
STEPS = 500
LR = 0.05
MAX_SHIFT = 10
RANGE_SD = 2.5  # free range, in channel spreads, before the range penalty starts
ROUGH_FREE = 1.5  # frame-to-frame jumpiness allowed, as a multiple of the real song's


@app.function(volumes=VOLS, gpu=GPU, timeout=3600)
def dreams(steps: int = STEPS):
    import numpy as np
    import soundfile as sf
    import torch

    os.makedirs(OUT, exist_ok=True)
    random.seed(0)
    R = Renderer()
    model = R.dit.model
    for p in model.parameters():
        p.requires_grad_(False)
    dec = model.decoder

    # --- capture the decoder's inputs during one untouched render: conditioning, and the clean song it ends on
    calls = []

    def pre(_m, _a, kw):
        calls.append({"x": kw["hidden_states"].detach().clone(), "t": kw["timestep"].detach().clone(),
                      "kw": {k: kw[k] for k in ("attention_mask", "encoder_hidden_states", "encoder_attention_mask",
                                                "context_latents")}})

    def post(_m, _a, _kw, out):
        calls[-1]["v"] = out[0].detach().clone()

    h1 = dec.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = dec.register_forward_hook(post, with_kwargs=True)
    plan = json.load(open(f"{SWEEP_OUT}/plans.json"))[PLAN]
    R.render(plan, None)
    h1.remove(), h2.remove()
    last = calls[-1]
    real = (last["x"] - last["v"] * last["t"][:, None, None]).float()  # [1, frames, 64]: the untouched clean song
    cond = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in calls[0]["kw"].items()}
    dtype = last["x"].dtype
    log(f"captured {len(calls)} decoder calls; song {tuple(real.shape)}, timesteps {[round(float(c['t'][0]), 3) for c in calls]}")

    mu = real.mean(1, keepdim=True)
    sd = real.std(1, keepdim=True) + 1e-6
    u_real = (real - mu) / sd
    rough_real = float((u_real[:, 1:] - u_real[:, :-1]).pow(2).mean())

    torch.set_grad_enabled(True)  # ACE may switch gradients off globally

    # --- read the layer's neurons
    acts = {}
    blk = dec.layers[LAYER]
    blk.mlp.down_proj.register_forward_pre_hook(lambda _m, a: acts.__setitem__("a", a[0]))

    names = list(UNITS)
    W_raw = torch.zeros(len(names), 6144, device=real.device)
    for r, n in enumerate(names):
        for i, w in UNITS[n].items():
            W_raw[r, i] = w
    B = len(names)
    # each neuron is read in units of its own spread on the real song (set per timestep below), so that in a group
    # a naturally loud neuron does not drown out a quiet one, and readings compare across neurons
    W = {"w": W_raw}

    def expand(v):
        return v.expand(B, *v.shape[1:]).contiguous() if torch.is_tensor(v) else v

    condB = {k: expand(v) for k, v in cond.items()}

    def run(x0, t, gen):
        """Unit readings [B] (time-averaged) and the raw neuron activations, for clean songs x0 [B, frames, 64]."""
        noise = torch.randn(x0.shape, generator=gen, device=x0.device)
        xt = (t * noise + (1 - t) * x0).to(dtype)
        tt = torch.full((x0.shape[0],), t, device=x0.device, dtype=dtype)
        dec(hidden_states=xt, timestep=tt, timestep_r=tt, use_cache=False, **condB)
        a = acts["a"].float()  # [B, positions, 6144]
        return (a * W["w"][:, None, :]).sum(-1).mean(1), a

    def measure(x0, t, draws=8):
        """Mean unit reading over several noise draws, without jitter: how strongly this song switches the unit on."""
        gen = torch.Generator(device=x0.device).manual_seed(123)
        with torch.no_grad():
            return torch.stack([run(x0, t, gen)[0] for _ in range(draws)]).mean(0)

    def decode(x0):
        wav = R.dit.vae.decode(x0.transpose(1, 2).contiguous().to(R.dit.vae.dtype)).sample.float()
        return wav.cpu().numpy()  # [B, channels, samples]

    def save(wav, path):
        peak = float(np.abs(wav).max())
        sf.write(path, (wav / max(peak, 1e-6) * 0.89).T, 48000)  # peak-normalised to about -1 dBFS, to protect ears
        return peak

    with torch.no_grad():
        real_peak = save(decode(real)[0], f"{OUT}/untouched.wav")

    results = {"plan": PLAN, "layer": LAYER, "units": {n: {str(k): v for k, v in UNITS[n].items()} for n in names},
               "timesteps": TIMESTEPS, "steps": steps, "lr": LR, "range_sd": RANGE_SD, "rough_free": ROUGH_FREE,
               "untouched_peak": real_peak, "dreams": []}
    total, done, t0 = len(TIMESTEPS) * len(STARTS), 0, time.time()
    for tname, t in TIMESTEPS.items():
        W["w"] = W_raw
        with torch.no_grad():
            gen = torch.Generator(device=real.device).manual_seed(5)
            a = torch.cat([run(real.expand(B, -1, -1).contiguous(), t, gen)[1][0] for _ in range(8)])  # [positions x draws, 6144]
            spread = a.std(0).clamp(min=1e-4)
        W["w"] = W_raw / spread
        song_reading = measure(real.expand(B, -1, -1).contiguous(), t)
        for start in STARTS:
            gen = torch.Generator(device=real.device).manual_seed(7)
            init = torch.randn(B, *real.shape[1:], generator=gen, device=real.device) if start == "noise" else u_real.expand(B, -1, -1)
            u = init.clone().requires_grad_(True)
            opt = torch.optim.Adam([u], lr=LR)
            # readings are put on a common scale: the spread of each unit over time and noise on the real song
            with torch.no_grad():
                _, a = run(real.expand(B, -1, -1).contiguous(), t, gen)
                scale = (a * W["w"][:, None, :]).sum(-1).std(1).clamp(min=1e-3)
            curve = []
            for step in range(steps):
                shift = random.randint(-MAX_SHIFT, MAX_SHIFT)
                gain = random.uniform(0.85, 1.15)
                x0 = mu + sd * torch.roll(u, shift, dims=1) * gain
                reading, _ = run(x0, t, gen)
                out_of_range = torch.relu(u.abs() - RANGE_SD).pow(2).mean((1, 2))
                rough = (u[:, 1:] - u[:, :-1]).pow(2).mean((1, 2)) / rough_real
                loss = (-reading / scale + 10 * out_of_range + torch.relu(rough - ROUGH_FREE)).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                curve.append([round(float(v), 4) for v in reading.detach()])
                if step % 50 == 0 or step == steps - 1:
                    log(f"[{tname} t={t} start={start}] step {step}/{steps}: " +
                        ", ".join(f"{n} {float(v):.2f}" for n, v in zip(names, reading.detach())))
            with torch.no_grad():
                x0 = mu + sd * u.detach()
                final = measure(x0, t)
                wavs = decode(x0)
            for r, n in enumerate(names):
                fname = f"{tname}__{start}__{n}.wav"
                peak = save(wavs[r], f"{OUT}/{fname}")
                results["dreams"].append({
                    "unit": n, "timestep": tname, "t": t, "start": start, "file": fname, "peak": peak,
                    "reading_on_song": float(song_reading[r]), "reading_on_dream": float(final[r]),
                    "scale": float(scale[r]), "curve": [c[r] for c in curve],
                    "out_of_range": float(torch.relu(u[r].abs() - RANGE_SD).pow(2).mean()),
                    "rough_vs_song": float((u[r, 1:] - u[r, :-1]).pow(2).mean() / rough_real),
                })
            done += 1
            el = time.time() - t0
            log(f"{done}/{total} batches ({100 * done / total:.0f}%), {el / 60:.1f} min, ETA {el / done * (total - done) / 60:.1f} min")
            json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
            runs.commit()
    log("done")
