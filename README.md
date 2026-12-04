# H3MotionRefSteer

English | [简体中文](README_zh.md)

## v0.2.0-roi.1: local query bias experiment

Optional `query_roi` and `roi_feather` restrict `logit_ref` / `logit_nb` to a target rectangle within selected time slices. No extra sampling pass or time tokens; native RoPE, MODEL-only ports and existing parameter order are preserved. Blank ROI retains legacy whole-slice behavior. Neighbor bias now works without `ref_img`; reference bias and V gain still require reference visual rows.

This is a numerically tested experiment. **Video quality improvement and superiority to De-RoPE have not been demonstrated.** Historical offline measurements and tuning advice below are not quality validation for this release.

| New input | Default | Meaning |
|---|---|---|
| `query_roi` | empty | Normalized `x0,y0,x1,y1` (left, top, right, bottom), each in 0–1; e.g. `0.35,0.15,0.65,0.45`. Selects target queries, not reference keys. |
| `roi_feather` | 0.15 | Inward feather width as a fraction of the rectangle's width/height on each axis. 0 = hard edge; otherwise smoothstep rounded to `0,.25,.5,.75,1` to bound grouped attention calls. Ignored for blank ROI. |

Selection uses patch centers in the actual target DiT grid, including native patch padding (normally about 32×32 output pixels per token). Area-normalized RoPE coordinates are not interpreted as pixels. A rectangle containing no nonzero-weight patch centers raises a clear error. This is a fixed canvas rectangle, not face tracking; a face leaving the rectangle no longer receives direct bias there.

`motion_tokens` remains **zero-based latent time-slice indices**, with repeating `(1,4,4,4,4)` frame spans, not output frame numbers divided by four. Start the controlled comparison with `live_detect=off` and explicit slices. Legacy `auto` detection is unchanged and is not a local face detector. ROI does not restrict `ref_gain`; keep it at 1 for local comparisons. Unselected queries receive no direct bias in this attention call, but later layers can propagate changes; final background pixels are not guaranteed unchanged.

### Controlled comparison

[examples/roi_ab.json](examples/roi_ab.json) provides node parameter arms, **not a runnable workflow**. Replace the example slices and rectangle with the actual defective region, then hold seed, inputs, references, model, sampler, steps, resolution, decoding and encoding fixed. Compare zero bias, whole-slice neighbor bias, ROI neighbor bias, ROI reference bias, and both. Strengths `0.5/1.0` and blocks `20-29` are experimental doses, not recommended defaults or validated layers.

Save continuous clips, aligned original frames and face crops; evaluate identity, background, motion continuity, flicker, seams, time and peak memory. Disable the intervention if it fails or regresses. A sharper still alone is insufficient. No user-selected quality comparison input was available during this implementation; no generation job or ComfyUI restart was performed.

### Validation (2026-12-04)

26 tests pass on each of CPU and CUDA: independent softmax oracle; rectangular/permuted grids and time mapping; hard/feathered ROI; unselected queries; neighbor-only operation without references; zero strength; native RoPE/shape; broadcast mask and backend fallback; forward cleanup on success/failure; existing memory preparation and interface tests.

```powershell
python -B test_attention.py
$env:H3MS_TEST_DEVICE = 'cuda'
python -B test_attention.py
$env:H3MS_BENCH_TOKENS = '32768'
python -B bench_attention.py
```

Run with the Python environment containing ComfyUI dependencies. Measured with Python 3.13, PyTorch 2.13.0+cu130, RTX PRO 6000 Blackwell, 42 heads, head_dim=128, BF16, two warmups and three measurements. One observation at 32768 tokens, **attention only** (excludes model loading, QKV projection and ROI map construction):

| Backend | Plain ms | Whole-slice ms | Small feathered ROI ms | Extra peak MiB: plain / whole / ROI |
|---|---:|---:|---:|---|
| PyTorch | 64.44 | 71.98 | 72.16 | 336.0 / 420.13 / 348.37 |
| Kitchen INT8 | 37.19 | 51.70 | 52.99 | 1177.50 / 819.60 / 1177.50 |

Small ROI selects 1568/32768 queries. Bias storage is `[1,1,1,S]`, queries are chunked at 4096, and auxiliary indices live only within one forward. **Local does not guarantee faster or lower-memory execution**: at 4096 tokens PyTorch whole-slice/ROI takes 1.15/2.00 ms. A near-full-frame feathered ROI across all time slices at 32768 tokens takes 85.77/92.03 ms for PyTorch/INT8. INT8 ROI relative RMS difference from PyTorch is about 1.69%. Full-model and long-video behavior remain unverified.

---

A training-free, inference-time attention-steering node for **MiniMax H3 Ref2VA** (reference image/video → video) in ComfyUI. No retraining, no weight changes: during sampling it gives attention a push — on motion-heavy time slices it forces queries to look at the reference image more and to stop copying adjacent frames, stabilizing faces and identity during fast action (anti melt-face / face-swap / character drift).

- Node name: `H3 Motion Ref-Steer` (category `minimax_h3/steering`)
- Shape: **MODEL-only** (MODEL in, MODEL out). It never touches latents — connect the original latent straight to the sampler.
- Zero extra dependencies: ComfyUI internal APIs only, pure Python.

---

## What it fixes

The classic H3 Ref2VA failure: the face matches the reference while standing still, but **melts, swaps, or drifts as soon as the action gets big**. Mechanically, attention is decided per-token, per-layer: during violent motion, target tokens prefer copying the ready-made answer from neighboring frames (blurry but cheap) instead of looking back at the reference (far but faithful). Offline forensics (see the chain below) measured it: calm-region tokens spend 42–50% of attention mass on themselves; broken-region tokens steal −7.4pp of self-mass and hand it to neighbors; and the reference channel was never the main highway anyway — baseline ~7%. It was not robbed; it was simply ignored.

This node adds a pre-softmax additive bias for queries on "motion time slices": positive on reference columns, negative on adjacent latent time slices.

## Install

1. Make sure your ComfyUI supports MiniMax H3 (i.e. `comfy/ldm/minimax/model.py` and `comfy_extras/nodes_minimax_h3.py` exist — the version with the `MiniMaxH3ReferenceToVideo` node) and you have the H3 model weights.
2. Clone into `custom_nodes`:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/anitman/H3MotionRefSteer.git
   ```

   (No git? Download the ZIP and unpack as `custom_nodes/H3MotionRefSteer/`, with `__init__.py` at the folder root.)
3. **Restart ComfyUI.** ⚠ ComfyUI does not hot-reload custom_nodes; a restart is required after any edit.
4. Verify: on the first sampled step the console prints the activation fingerprint:

   ```
   [H3MotionRefSteer] native-mask on: ref_gain=1.00 ... logit_ref=1.50 logit_nb=1.50 ...
   ```

   If you do not see `native-mask on`, the intervention is not live (this fingerprint exists because the project was once bitten by silent no-ops — see Step 8 of the forensics chain).

## Usage

Splice the node between the model and the sampler:

```
[Load H3 model / MiniMaxH3ReferenceToVideo] → MODEL → [H3 Motion Ref-Steer] → MODEL → [KSampler chain]
```

Latents do not pass through this node — wire the latent from `MiniMaxH3ReferenceToVideo` directly to the sampler.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `ref_gain` | 1.0 | Volume gain (1.0–6.0) on reference rows' V vectors. Changes "how much comes back", **not "who is looked at"**; too high = "richer but less similar" |
| `gain_blocks` | `0-49` | DiT blocks where the V gain applies (`0-49` or list `1,3,5`) |
| `logit_ref` | 0.0 | **Positive bias** (nats) from motion-slice queries to all reference columns. The main anti-drift lever; measured starting dose **+1.3–1.7** |
| `logit_nb` | 0.0 | Strength of the negative bias on **adjacent latent time-slice** columns for the same queries (the actual bias is negative). Start at **1.5**, up to 3.0 in heavy zones; the slice itself and far slices are untouched |
| `logit_blocks` | `0-49` | Blocks where the logit bias applies. Block 24 had the worst neighbor hijack in measurements (40.6%); full range 0–49 recommended |
| `live_detect` | `auto` | `auto` = detect motion slices from model features during sampling (once per forward, at the first active logit block); `off` = use `motion_tokens` |
| `sensitivity` | 1.0 | Detection threshold factor — higher is pickier. **Not a face strength** |
| `motion_tokens` | empty | Zero-based latent time slices, e.g. `89-92`, with repeating `(1,4,4,4,4)` frame spans, not output frame numbers. `off` + empty = logit steering fully off |

### Recommended start

- **Baseline: `ref_gain=1.0`, logit only** — `logit_ref=1.5`, `logit_nb=1.5`, blocks 0–49, `live_detect=auto`.
- Core insight: **the V side changes concentration, the logit side changes direction — two orthogonal knobs.** Identity drift is fixed by direction (logit); volume only distorts.
- `logit_ref` boosts the whole `ref_img` segment set uniformly; it cannot focus on "the face in the reference" vs "the background in the reference". Spatial/person correspondence is out of scope.
- Doses come from offline measurement (single timestep, constant conditioning, cropped context): direction is reliable, absolute values need per-clip tuning.

## Design: three levers

Picture attention as a classroom where every token asks around for information, and the reference image is the standard portrait pinned on the wall:

| Lever | What it does | Analogy | Property |
|---|---|---|---|
| `ref_gain` | Scale V rows of the reference | The portrait speaks louder | Softmax probabilities unchanged; only the amount of retrieved content changes |
| `logit_ref` | +bias on reference columns for motion queries | Make these students look at the portrait | Truly changes attention **direction**; main anti-drift lever |
| `logit_nb` | −bias on adjacent-slice columns for the same queries | No copying the neighbor's homework | Surgical; kills "copy-the-adjacent-frame" shortcuts |

### Hook point: the official back door

H3's `DiTBlock.forward(..., attention=None)` lets a patch mechanism inject an attention replacement; the legit entry is `ModelPatcher.set_model_patch_replace(..., "dit", ("double_block", i))`. Note that H3 does **not** support the old UNet `attn1_patch/attn2_patch` — those silently no-op on H3 (an early trap we stepped in). The official attention call hard-codes `mask=None`: the reference just sits in the sequence and the model decides how much to look. This node adds its bias on top of that zero-mask full self-attention.

## The math

### Notation

H3's DiT runs **one concatenated sequence** X = [text; cond; cond_audio; ref_img; ref_audio; audio; video] of length S; every one of the 50 `DiTBlock`s does full self-attention (any token sees any token; the official attention call hard-codes `mask=None`). For query row i, write the pre-softmax score

$$
s_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_{head}}},\qquad p_{ij}=\mathrm{softmax}_j(s_{ij}),
$$

where q, k come from the block's own `qkv_proj`, RMS-norm and fused RoPE. Let **R** be the set of rows of all `ref_img` segments (reference image + visual rows of reference video; excludes ref_audio and the fl2va cond rows), and let **G(0…T−1)** be the partition of the video segment into latent time slices, grouped by jumps in the temporal axis of `position_ids`. Because of `(1,4,4,4,4)` patchification, one latent slice is not 4 output frames — all slice indices in this node are latent-slice numbers, not frame numbers.

### Lever 1 — reference V gain (concentration, direction-preserving)

In-place, before attention: $v_r \leftarrow \gamma\, v_r$ for all $r\in R$ (an `index_copy_` on those rows; the whole V is never cloned). Since Q and K are untouched, the probabilities $p_{ij}$ are unchanged and the output becomes

$$
o_i=\sum_{j\notin R}p_{ij}v_j+\gamma\sum_{r\in R}p_{ir}v_r .
$$

Note what is deliberately **absent**: renormalization. Raising γ amplifies the retrieved reference content without moving any probability mass — exactly why "louder ≠ more similar" and why large γ distorts. Baseline γ = 1.

### Lever 2 — pre-softmax logit bias (direction)

Let M be the selected motion slices. For query rows i belonging to a motion slice m(i) ∈ M:

$$
s'_{ij}=s_{ij}+\beta_{ref}\cdot\mathbf{1}[j\in R]\;-\;\beta_{nb}\cdot\mathbf{1}\big[j\in G(m-1)\cup G(m+1)\big],
$$

and $s'_{ij}=s_{ij}$ for every non-motion query (which then runs the completely native unmasked path). The new distribution is $p'_{ij}=\mathrm{softmax}_j(s'_{ij})$.

**Dose calculus.** Adding $\beta_{ref}$ multiplies the reference columns' odds by $e^{\beta_{ref}}$, so the reference mass moves from $p_0$ to

$$
p^{\ast}=\frac{e^{\beta}\,O_0}{1+e^{\beta}\,O_0},\qquad O_0=\frac{p_0}{1-p_0}
\quad\Longleftrightarrow\quad
\beta_{ref}\ge \ln\frac{p^{\ast}/(1-p^{\ast})}{p_0/(1-p_0)} .
$$

The attention-weighting experiment (E8) measured baseline $p_0\approx 7\%$; the target was ≈25%:

$$
\beta_{ref}\ge \ln\frac{0.25/0.75}{0.07/0.93}\approx 1.49\ \text{nats}.
$$

Check: β=1.3 → p\* ≈ 22%; β=1.5 → ≈25%; β=1.7 → ≈29%. This is where the recommended `logit_ref` starting dose 1.3–1.7 comes from. Neighbor suppression works symmetrically — neighbor-column odds × $e^{-\beta_{nb}}$ (neighbors carry 33.4% of mass at the broken-window entry vs 10% in calm regions, which is why `logit_nb` starts at 1.5).

Caveat: $\beta_{ref}$ raises **all of R uniformly** — no spatial re-weighting inside the reference ("look at the face, not the background"). That would need spatial/person correspondence, deliberately out of scope.

### Live motion detection (`auto`)

Run once per denoiser forward (at the first active logit block; all other blocks reuse the result). With x the block's input features and slice groups G(t):

$$
\mu_t=\mathrm{mean}_{rows\in G(t)}\, x \ \text{(float32, per channel)},\qquad
tv_t=\frac{1}{C}\sum_c\left|\mu_{t+1,c}-\mu_{t,c}\right|,
$$

$$
score_t=tv_{t-1}+tv_t \qquad\text{(boundary slices get one term)}.
$$

Degenerate guard: if $\mathrm{std}(score)<0.8\cdot\mathrm{mean}(score)$ the whole clip changes uniformly (no structure / no hotspots) → no motion selected. Otherwise

$$
thr=\mathrm{mean}(score)+\text{sensitivity}\cdot\max\!\big(\mathrm{std}(score),\,0.3\cdot\mathrm{mean}(score)\big),
$$

and slice t is a motion slice iff $score_t>thr$. This is a whole-slice feature-mean heuristic — **not optical flow, not face tracking**.

### Why not RoPE phase (the failed v1)

The first version tried to down-weight adjacent tokens by shifting the temporal RoPE phase (parameter `alpha`). Offline sweeps hit a hard ceiling: of 16 temporal frequency channels only ~5 genuinely distinguish adjacent tokens, and the highest-frequency one is aliased (6.667 rad ≈ 2π+0.38 — the position encoding itself declares "neighbor ≈ self"), so the effect saturates at alpha ≈ 1.2–1.6. Root cause is structural: the gate lives in the **content** logits — W_q/W_k learned during training (where action-period ground truth was blurry) to stop looking back at crisp references during action. A phase key cannot open a content lock; only direct pre-softmax score intervention works. The whole alpha/blocks/ramp stack was subsequently deleted.

### Memory & complexity (engineering math)

- A naive additive mask is S×S. At S ≈ 3×10⁵ tokens that is 9×10¹⁰ elements × 2 B = 1.8×10¹¹ B ≈ 168 GiB — impossible.
- This implementation: inside one time slice **every query and every head shares the same key bias**, so a single vector b ∈ R^{1×1×1×S} broadcasts: b[R]=+β_ref, b[adjacent]=−β_nb. Memory: S·2 B ≈ 0.6 MB at 300k tokens. Queries are chunked 4096 rows per kernel call. (This is the single most important trade-off in the codebase.)
- Sparse-friendly rule: if motion rows < S/4, the whole sequence first runs **unmasked** native attention (keeping sparse/fast dispatch), then only motion rows are recomputed and overwritten; otherwise a span-partitioned preallocated output is used.
- Attention compute itself stays O(S²) — the wins are memory and dispatch, not asymptotics. Measured overhead at 32768 tokens (single observation): +15% (PyTorch backend), +39% (kitchen INT8).
- Sampling headroom: from the noise shape (B, C, F, H, W), tokens = B·F·⌈H/2⌉·⌈W/2⌉ and the reservation is tokens × 34048 × 2 B × 1.15 — an empirical per-token dense-attention activation estimate carried over from earlier versions. It is raised only inside the prepare-sampling window and restored in `finally` (even on exception); a higher existing reservation is never lowered.

## How we got here: the forensic chain

This node was argued into existence by a chain of A/B tests and regression experiments (full evidence archive in the author's local `output/ab/forensics_20261126/`), not designed at a whiteboard:

**Step 0 — doubt your eyes first.** "x0 previews look fine mid-sample, but the final video is broken" turned out to be a preview node that, with `preview_frames=1`, always decoded only token 0 — the "fine face" was always frame 1. Lesson: validate the measurement tool before arraigning anyone.

**Step 1 — native vs isolated-token decode.** Same broken latent, two knives: full-stream native VAE decode (5-token causal window) gave sharpness lapvar ≈ 0.0011–0.0013 at the broken tok88; decoding the single token with zero temporal context gave 0.0106 — **5× sharper, body still human-shaped, face with no features**. Calm tokens agreed between methods (<10%). → The case splits in two: body-level "figure vanishing" happens **in the decoder** (context smears it); face-level "no features" survives even isolated decoding — the latent never contained it. That is the model's fault, and this node's jurisdiction.

**Step 2 — acquit the VAE.** Encode→decode round trips on real fight footage keep 89.3% sharpness on fast frames vs 96.9% on slow ones, zero structural errors. → "the VAE can't decode fast motion" excluded; fast motion only pays a mild softness tax. The question is whether **generation writes clean latents**.

**Step 3 — own-vs-prev regression convicts the causal window.** For the broken tok88, R² against its own frame collapses to 0.548 while R² against the *previous* frame wins at 0.619 — old-frame content splashed onto the current frame = the decoder's causal attention window misalignment. (Side note: vision models looking at thumbnails judged three different directions in three tries — discarded. Quantitative claims need pixel regression, not eyeballs.)

**Step 4 — context reset as diagnostic treatment.** Cutting the broken window at its entrance and decoding segments independently lifts tok88's own-R² from 0.548 to 0.959 — entrance-frame reset cures it; tok90 is fine either way. But tok91/92 stay at 0.11–0.32 reset or not — **the latent itself is a garbage superposition; nobody can save it**. → Responsibility split: window-entrance frame = decoder's crime (the sister project handles it); inside the window = generator's crime — **this node's territory**.

**Step 5 — attention weighing gives the motive numbers.** Loading the 34 GB UNET + a real refmod offline and hand-computing softmax per block, bucketing each query's attention into self / neighbors / far / reference / text / audio: calm = copies itself (dt0 0.42–0.50); broken zone = steals from itself to give neighbors (self −7.4pp, neighbors +8.1pp, window entry at 33.4% neighbor share vs 10% calm); **the reference was never a main channel** (baseline ~7%, drops only ~1pp when broken). → Intervention doses come straight out: +1.3–1.7 nats to lift ref to ~25% (see dose calculus above), neighbor suppression starting at 1.5–3.0.

**Step 6 — try RoPE phase, hit the ceiling, swap weapons.** See "Why not RoPE phase" above — this is what forced the logit-bias design.

**Step 7 — layered A/B fixes the defaults.** `logit_ref`/`logit_nb` measurably help small-face retention and character drift; large `ref_gain` alone makes it "richer but less like the reference" — V gain changes the amount recovered, never the direction (E8 showed ref loses on direction; volume cannot win a competition it is not entering). → **Direction via logits, concentration via gain, `ref_gain=1` baseline.**

**Step 8 — two silent-no-op accidents shaped the engineering discipline.**
- The old logit path via `flex_attention score_mod` hit a GBK `UnicodeDecodeError` on Windows cp936 and **silently fell back to unmasked attention**: 2275 log lines all flex=False — parameters nonzero, work zero. Lesson: **every intervention must ship with an activation fingerprint** (today's `native-mask on` banner; the mask contract is in test assertions).
- v2's two-stage sampling "always OOMs at step 3": two leaks — a full V `clone()` per layer (~5 GiB × 50 layers/step) shattering the VRAM pool, and a `data_ptr()`-keyed cache pinning a 292 MB rotation table every step. Fixes: in-place `index_copy_` + LRU-1, and the standing rule "never clone [S,*] on the hot path; per-forward scratch is incinerated on exit".

> One-line summary: **verify the tools → native/iso-tok split decoder crime vs model crime → round-trips acquit the VAE → regression + reset pin the causal window → attention weighing yields the dose → the RoPE ceiling forces logits → layered A/B fixes parameters.**

## Implementation & trade-offs

- **Never build S×S masks**; one broadcast key-bias vector per slice; queries in 4096-row chunks.
- **Minimal overwrite**: motion rows <25% → full unmasked pass first, then recompute only motion rows; zero motion rows → native `optimized_attention`, bit-identical to the official path.
- **QKV fully reuses the block**: `qkv_proj`, QK norm, and the fused RoPE kernel (`rms_rope_split_half_`) on the same fused path as official; V gain is an in-place `index_copy_` on reference rows only.
- **Hot-path discipline**: never clone `[S,*]` tensors; one module-level scratch (`_RUNTIME`) per denoiser forward, shared by all 50 blocks, destroyed on exit (including interrupted steps) — no cross-forward leaks, no pollution of ComfyUI's memory allocation plan.
- **Backend compatibility**: always the native ComfyUI dispatcher (SageAttention, kitchen INT8, etc. still hit); the single exception is xFormers on Blackwell raising `NotImplementedError` for additive masks, in which case only that masked call falls back to SDPA with the bias preserved; unmasked errors propagate — OOM is never swallowed.

## Tests & performance

`test_attention.py` (kept locally; ignored by this repo's `.gitignore`): 15 checks each on CPU and CUDA — independent-softmax reference solutions for both biases and their composition, bit-exact agreement with the official path on unselected queries, zero-bias = native path, V gain leaves Q/K untouched, backend mask contract, fallback when masked kernels are unavailable, MODEL-only interface, VRAM-reservation failure recovery.

`bench_attention.py` (reduced-scale bench, 32768 tokens, single observation): +15% overhead (PyTorch biased vs unbiased), +39% (kitchen INT8); INT8-vs-PyTorch output RMS difference ~1.69%. **Not** whole-workflow overhead.

## Known limits (honest list)

- **No full Ref2VA finished-clip A/B yet**; no long-video (~300k token), concurrency, multi-override stacking, ROCm/MPS validation. We do **not** claim image quality is improved.
- Live detection is a slice-level mean heuristic: can miss local face motion; periodic selections (5,10,15…) have been observed (cause not located).
- A third-party attention override that ignores masks will swallow this node's bias; other `dit` block replacements that drop `args["attention"]` will clobber it.
- Forensic doses come from a single t=500, constant-conditioning, cropped-context offline measurement: direction reliable, absolute dose needs per-clip tuning.
- This node does not modify ComfyUI core, the VAE, or reference-noise parameters.

## Debugging

`H3MS_DEBUG=1` (per-forward) / `2` (per-block) writes memory and activation logs to `h3ms_debug.log`. ⚠ Old logs (if any exist) do not describe the current run — trust the current startup's `native-mask on` banner.

## Sister project

The decode-side counterpart is `H3DecodeSteer` (also a custom_node; zero official-file edits via instance-level shadow methods installed only inside decode contexts: `xtime_strength` cross-frame negative bias, `clip_reset` hard clip joins, `twindow` LTX-style hard temporal window). The sampling side decides whether the detail is written into the latent; the decode side decides whether what was written survives decoding — the two jurisdictions are delimited by the forensic chain above.

## License

No license attached yet; contact the author before use.
