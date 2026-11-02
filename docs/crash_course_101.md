# Interpretability for ACE-Step 1.5: a 101 and crash course

Written 2026-11-02. It starts from the Goodfire essay "Neural Networks Are Already Clean" and our own
`research_log.md`. Then it maps the older and the music-specific work that we skipped.

**How sure each source is.** I read the TADA paper's full text, and I read the Goodfire essay
directly. For the other music papers I read only abstracts and excerpts, so their numbers are what
the authors claim, not what I checked. The classic papers in section 2 are cited from memory, so
check the links before quoting them.

---

## 0. Where we are, in one paragraph

Our method so far is Lyra's: push one neuron up or down, generate, then look at the result (for text)
or listen to it (for us). It is "neuron-first": we start from the model's parts and ask what each one
does. That works, but it is slow for music for two reasons. First, there are a lot of parts (28 planner
layers × 6,144 neurons, plus 24 renderer layers). Second, the judge is a human listening, which is the
slowest and least repeatable judge there is. Most of the shortcuts below attack one of those two costs.

---

## 1. Five ideas that a decade of interpretability rests on

### 1.1 A concept is usually a *direction*, and a neuron is one possible direction

Inside the model, each position holds a list of a few thousand numbers (the "hidden state"; 2,048
numbers in both the ACE planner and the renderer). Think of that list as a point in a space with
2,048 axes. The long-running finding is that many concepts correspond to a *direction* in that space.
Move the point along the "piano" direction and the model behaves more piano-ish.

A neuron is one particular direction: the one its weights happen to point along. Goodfire's essay
argues that, with good tools, most neurons turn out to have one clear job, so studying neurons is fine.
But a concept you care about need not line up with any single neuron. **Why this matters for us:** we
don't have to find the piano neuron. We can *build* a piano direction directly and then ask which
neurons point along it.

### 1.2 Two ways to find a direction: look, or ask

- **Look (unsupervised).** Take what's there and describe it: single neurons (what we do now), or
  *sparse autoencoders* (SAEs). An SAE is a small extra network trained to rewrite each hidden state
  as a mix of a few items from a big dictionary of directions. The hope is that each item is one
  concept. This is good for *discovering* things you didn't know to look for. It is expensive, and
  Goodfire argues it is often unnecessary.
- **Ask (supervised).** You choose the concept, make two piles of inputs (with piano / without piano),
  record the hidden states, and subtract the average of one pile from the other. That difference is
  the direction. This is called "difference of means", or *contrastive activation addition* (CAA)
  when you then add it back to steer. **Why people reach for it:** it costs a couple of hundred
  forward passes and no training, and you get a direction for exactly the concept you named.

Our neuron sweep is the expensive "look" route. For concepts we already know we want (piano, vocals,
tempo, mood, key), the cheap "ask" route was always available.

### 1.3 Reading is far cheaper than writing

- **Reading = probing.** Train a tiny classifier (often just a weighted sum) on hidden states to
  predict a label ("is there piano?", "what's the bpm?"). If it succeeds at layer 12 and fails at
  layer 3, the information is present by layer 12. You need one forward pass per example: no
  generation, no rendering, no listening.
- **Writing = steering.** Change the hidden state and see what comes out. This is what proves the model
  *uses* the direction, not just that the information is there. But each test costs a full generation.

The usual order is: read first to narrow down where to look, then write to confirm. We went straight
to writing across everything.

### 1.4 Find *where* before *what*: activation patching

Run the model twice: once with prompt A ("lo-fi with piano"), once with prompt B ("lo-fi"). Then rerun
B but paste in A's internal values at one layer only. If the piano comes back, that layer carries the
piano. Repeat per layer: that is 24 runs per concept, not 6,144 × 24. This is called *activation
patching* or *causal tracing*. It was popularised by the ROME work on where facts live in language
models.

### 1.5 Replace ears with automatic judges

The text world uses a language model as the judge. Music has its own judges, which we've barely used:

| Question | Tool | Notes |
|---|---|---|
| Does the clip match a text description ("piano", "sad")? | **CLAP**, **MuQ-MuLan** | These turn text and audio into comparable vectors, so you can score how well a clip fits a word. TADA uses both. A known weakness: a clip can sound damaged and still score high. |
| Is the audio still good? | **Audiobox Aesthetics**, **FAD**, MuQ-Eval | Catches "the push broke it". |
| Which instruments / genre / mood? | **Essentia** classifiers | One MusicGen paper found Essentia tags more reliable than labels written by an LLM. |
| Tempo, key, beats | librosa / madmom / Essentia | We already get bpm and key from the planner's notes; these measure what the *audio* actually did. |
| Did one instrument vanish? | **Demucs** stems | We saw a 43–57 dB drop in the "other" stem for N5455. That is exactly this kind of measure. |

**Why this is the biggest single win:** once a measure exists, a sweep can rank 10,000 pushes overnight,
and you listen only to the top 20.

---

## 2. What image diffusion research already knows (and why it transfers)

ACE's renderer is a *diffusion* model: it starts from noise and cleans it up over several steps, guided
by the plan and the caption. Image models work the same way, and they have been studied since 2022.

- **Early steps decide the layout; late steps add the detail.** This is one of the most repeated
  findings in image diffusion. **Our N5455 result fits it exactly:** the piano disappeared when we
  pushed in the early steps and not when we pushed in the late steps alone. In music terms, the
  arrangement (which instruments are present) is likely fixed early, and timbre and texture later.
  Practical upshot: always split pushes into early and late steps, and expect "what plays" concepts
  early and "how it sounds" concepts late.
- **The prompt enters through cross-attention.** In each layer, a "cross-attention" block lets the audio
  being built look at the text. Editing what flows through that block (the Prompt-to-Prompt method) is
  the classic way to change one thing while keeping the rest. I checked: **every one of ACE 1.5's 24
  renderer layers has a cross-attention block** (`acestep/models/turbo/modeling_acestep_v15_turbo.py:468`).
- **A semantic space at the bottleneck.** Kwon et al. (2022, "Diffusion models already have a semantic
  latent space") found that the middle of an image U-Net acts as a clean control panel for edits.
- **Concept sliders.** Gandikota et al. (2023) trained small add-on weights (LoRAs) that act as
  sliders for "older / younger" and similar. It is the trained cousin of CAA.
- **SAEs on a few-step model.** Surkov et al. ("One-Step is Enough", NeurIPS 2025) trained SAEs on SDXL
  Turbo. They found different blocks specialise: one for composition, one for local detail, one for
  colour and style. **Why it's relevant:** ACE's renderer is also a turbo (8-step) model, and they
  found features learned on one step carried over to multi-step runs.
- **SAEs that know about time.** TIDE (2025) trains SAEs on diffusion transformers per step range.
  It reports that early edits help match the prompt and later ones refine detail.

---

## 3. Music-specific work: much of this has been done on neighbouring models

### 3.1 TADA! (Staniszewski et al., Feb 2026). The closest prior work, and it includes ACE-Step

- Models: AudioLDM2, Stable Audio Open, and **ACE-Step** (the first version, cited as arXiv 2506.00045,
  also 24 layers).
- Method: activation patching on cross-attention (idea 1.4) to find which layers matter, then CAA
  (idea 1.2) and an SAE in just those layers.
- Finding: a **"semantic bottleneck"**, a small run of consecutive layers that controls piano, vocals,
  genre, tempo and mood. For ACE-Step those were **layers 6 and 7 of 24**. Steering only there kept the
  audio intact far better than steering everywhere. Steering everywhere *except* 6–7 did almost
  nothing (piano alignment change −0.011, against 0.276 for layers 6–7).
- SAE: TopK, 4× expansion, k = 64, on layer 7. Features were picked per concept, and their directions
  summed. It did about as well as plain CAA.
- Judges: CLAP and MuQ for "did it move toward the concept", plus LPAPS, FAD and Audiobox Aesthetics
  for "did it keep the song".
- Gaps we could fill: they don't compare early and late steps, they only look at cross-attention (not
  the MLP neurons we study), and they don't touch the planner.

**For us:** this is a recipe we can run on ACE 1.5 almost unchanged. It also predicts something we can
check: is our renderer L12 N5455 outside their bottleneck (if 1.5 resembles v1)? Or has the bottleneck
moved?

### 3.2 SAEs on MusicGen (Singh, Cherep, Maes; ICLR 2026)

They trained SAEs on MusicGen and named thousands of features automatically. They used audio
classifiers, a multimodal LLM, and CLAP. They found familiar music concepts and also "coherent but
uncodified" patterns: real structure that music theory has no name for. **Why it's relevant:** it is
the "look" route done at scale, and it has an automatic labelling pipeline we could copy.
A follow-up (Dual-Contrastive SAE, ICML 2026) separates "which piece" from "how it's performed", and
can change the perceived performer while keeping the piece.

### 3.3 Probing for music theory: SynTheory (Wei et al., ISMIR 2024)

SynTheory is a free, synthetic, labelled dataset (tempo, time signature, notes, intervals, scales,
chords, progressions) built to probe music models. Probes found most concepts were readable inside
Jukebox and MusicGen. **Why it's relevant:** it gives us "with / without" piles for idea 1.2 and labels
for idea 1.3, without making any data.

### 3.4 Steering MusicGen with probes (Zhao et al., ICLR 2026)

They trained probes on SynTheory, took the probe's direction, and added it back during generation. They
report that generating a chosen note went from 0.23 to 0.82 accuracy, and that prompt adherence stayed
within about 0.02 of normal. One reviewer's complaint was reliance on synthetic data. **Why it's
relevant:** it shows "read, then write the same direction" works for music.

---

## 4. The planner is a language model, so the language-model toolkit applies

- **Our giant channels have a name: "massive activations"** (Sun et al., 2024). Many language models
  keep a few channels with values thousands of times larger than the rest, usually on the first or
  special tokens (our `<|im_start|>`, dims 1793 and 1999). They act as a fixed bias, not as content.
  The common practice is to leave them out when measuring how big a push should be. That answers one
  of the "untested" items in our 2026-10-27 entry: measure the ruler without them.
- **Steering vectors from contrasting prompts** (ActAdd, Turner et al. 2023; CAA, Rimsky/Panickssery
  et al. 2023; representation engineering, Zou et al. 2023). Feed in "a fast song" vs "a slow song",
  take the difference, and add it back. Phase 1's labelled notes (bpm, keyscale) make the score a
  number, which is rare luck.
- **Logit lens, Goodfire's methods, agent-written explanations**: already in the explorer.
- An open question: does the planner's phase 2 (audio codes, 5 per second) carry concepts linearly
  readable by a probe? That would let us study arrangement without rendering at all.

---

## 5. What this suggests we do differently

A loop that spends listening time only where it counts:

1. **Pick 4–5 concepts** we care about: piano present, vocals present, tempo, mood, maybe key.
2. **Make contrast piles once**: ~100 captions with and without each concept (or SynTheory for tempo
   and key).
3. **Read, don't listen**: record hidden states in every renderer and planner layer. Train a probe per
   layer, and take the difference of means per layer. This takes minutes on Modal, and it gives a "where does
   piano live" curve and a candidate direction per layer.
4. **Patch to confirm the location**: TADA-style, per layer, and also per step range (early vs late).
5. **Steer and score automatically**: CLAP/MuQ for the concept, Audiobox Aesthetics for damage, Demucs
   stems for instrument loss, a beat tracker for tempo. Listen to the top and bottom few only.
6. **Join it back to neurons**: measure how closely each neuron's output direction lines up with the
   concept direction (cosine similarity). That ranks all 6,144 neurons in a layer for "piano-ness" with
   no generation. Then test whether N5455 is near the top. This links the neuron-first explorer to the
   direction-first methods instead of replacing it.

What I'd *not* do first: train our own SAEs. TADA found they did about as well as CAA, and Goodfire
argues they often add noise of their own. They're worth it later for discovering concepts we can't name.

---

## Sources

Read in full or near-full:
- Goodfire / Cammarata, "Neural Networks Are Already Clean": https://already-clean.goodfire.com/
- Staniszewski et al., "TADA! Tuning Audio Diffusion Models through Activation Steering" (2026): https://arxiv.org/abs/2602.11910

Abstracts and excerpts only:
- Singh, Cherep, Maes, "Discovering and Steering Interpretable Concepts in Large Generative Music Models": https://arxiv.org/abs/2505.18186
- Dual-Contrastive SAEs (ICML 2026): https://icml.cc/virtual/2026/79281
- Wei et al., "Do Music Generation Models Encode Music Theory?" (SynTheory): https://arxiv.org/abs/2410.00872
- Zhao et al., "Steering Autoregressive Music Generation with Recursive Feature Machines": https://arxiv.org/abs/2510.19127
- Surkov et al., "One-Step is Enough: SAEs for Text-to-Image Diffusion Models": https://arxiv.org/abs/2410.22366 , demo https://sdxl-unbox.epfl.ch
- TIDE, temporal-aware SAEs for diffusion transformers: https://arxiv.org/abs/2503.07050
- MuQ-Eval: https://arxiv.org/abs/2603.22677 ; MusicEval: https://arxiv.org/abs/2501.10811
- ACE-Step (v1): https://arxiv.org/abs/2506.00045 ; ACE-Step 1.5: https://arxiv.org/abs/2602.00744

Classics, cited from memory (check before quoting):
- Kwon et al., "Diffusion Models Already Have a Semantic Latent Space" (2022): https://arxiv.org/abs/2210.10960
- Hertz et al., "Prompt-to-Prompt Image Editing with Cross Attention Control" (2022): https://arxiv.org/abs/2208.01626
- Gandikota et al., "Concept Sliders" (2023): https://arxiv.org/abs/2311.12092
- Meng et al., "Locating and Editing Factual Associations in GPT" (ROME, 2022): https://arxiv.org/abs/2202.05262
- Alain & Bengio, "Understanding intermediate layers using linear classifier probes" (2016): https://arxiv.org/abs/1610.01644
- Turner et al., "Activation Addition" (2023): https://arxiv.org/abs/2308.10248
- Rimsky/Panickssery et al., "Steering Llama 2 via Contrastive Activation Addition" (2023): https://arxiv.org/abs/2312.06681
- Zou et al., "Representation Engineering" (2023): https://arxiv.org/abs/2310.01405
- Sun et al., "Massive Activations in Large Language Models" (2024): https://arxiv.org/abs/2402.17762
