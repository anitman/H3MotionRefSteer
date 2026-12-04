"""H3 reference steering through value gain and motion-row attention biases.

Reference gain scales V rows without changing softmax probabilities. Motion
rows can receive a positive reference-key bias and a negative adjacent-frame
bias. The node patches MODEL only; it never receives or emits a latent.
Runtime maps belong to one model forward and are shared only by its blocks.
"""
import math
import os
import threading

import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.minimax import model as _m
from comfy.ldm.modules.attention import attention_pytorch

# Optional memory diagnostics: 1 = forwards, 2 = blocks.
_DBG = int(os.environ.get("H3MS_DEBUG", "0") or 0)
_LOG = None
if _DBG:
    _LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "h3ms_debug.log"),
                "a", buffering=1)


def _log(msg):
    if _LOG is not None:
        _LOG.write(msg + "\n")


def _alloc_stats():
    parts = ["alloc=%.2fG reserved=%.2fG" % (torch.cuda.memory_allocated() / 2 ** 30,
                                             torch.cuda.memory_reserved() / 2 ** 30)]
    # the Comfy model compiler's plan for this step: rogues are allocations it could
    # not fold in, and a plan that keeps growing per block is the OOM smell.
    graph = comfy.model_prefetch.MALLOC_GRAPHS.get(threading.get_ident())
    if graph is None:
        parts.append("graph=none")
    else:
        parts.append("graph peak=%.2fG virt=%.2fG phys=%.2fG rogues=%d" % (
            graph.peak_used / 2 ** 30, graph.virtual_bytes / 2 ** 30,
            graph.physical_bytes / 2 ** 30, graph.rogue_count))
    return " ".join(parts)


# Per-forward block scratch. The sampler runs one forward at a time on one thread,
# so a module slot is enough; cloning the model must not share runtime tensors.
_RUNTIME = None


def _parse_ranges(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.append((int(a), int(b)))
        else:
            out.append((int(part), int(part)))
    return out


def _parse_blocks(spec):
    spec = str(spec).strip()
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def _video_layout(layout):
    """Return groups=[(r0,r1),...] per video token in sequence rows."""
    segs = layout.segments
    offs = []
    if segs and len(segs[0]) == 3:
        offs = [(int(a), int(b), str(k)) for a, b, k in segs]
    else:
        cur = 0
        for e in segs:
            kind, n = e[0], int(e[1])
            offs.append((cur, cur + n, str(kind)))
            cur += n
    va = vb = None
    for a, b, k in offs:
        if k == "video" and b > a:
            va, vb = a, b
            break
    if va is None:
        return None
    ts = layout.position_ids[va:vb, 0]
    change = torch.nonzero(ts[1:] != ts[:-1]).flatten() + 1
    bounds = torch.cat([torch.zeros(1, dtype=torch.long), change,
                        torch.tensor([ts.numel()], dtype=torch.long)])
    groups = [(va + int(bounds[i]), va + int(bounds[i + 1])) for i in range(len(bounds) - 1)]
    return groups


def _ref_rows(layout):
    """Row indices of all ref_img segments, or None."""
    segs = layout.segments
    parts = []
    if segs and len(segs[0]) == 3:
        for a, b, k in segs:
            if str(k) == "ref_img":
                parts.append(torch.arange(int(a), int(b)))
    if not parts:
        return None
    return torch.cat(parts)


def _live_motion(h, layout, sensitivity):
    """Select time slices with unusually large changes in spatial-mean features.

    Computed once per forward at the first active logit block. This is a
    whole-slice heuristic, not face tracking or optical flow. Nearly uniform
    differences are skipped; noise and codec boundaries can still affect it.
    """
    x = h.detach()
    if x.dim() == 3:
        x = x[0]
    groups = _video_layout(layout)
    if not groups or len(groups) < 3:
        return []
    mus = torch.stack([x[a:b].mean(0, dtype=torch.float32) for a, b in groups])   # [T,C]
    tv = mus[1:].sub(mus[:-1]).abs().mean(dim=1)                                # [T-1]
    score = torch.zeros(len(groups), device=tv.device)
    score[:-1] += tv
    score[1:] += tv
    mean, sd = score.mean(), score.std()
    if float(sd) < 0.08 * float(mean):        # uniform TV -> no structure / no hotspots
        return []
    # Avoid selecting small fluctuations when the whole clip changes similarly.
    thr = mean + sensitivity * torch.clamp(sd, min=0.3 * mean)
    return [int(i) for i in torch.nonzero(score > thr).flatten()]


def _parse_roi(spec, feather):
    """Normalized target rectangle; blank retains legacy whole-slice steering."""
    if not math.isfinite(feather) or not 0.0 <= feather <= 0.5:
        raise ValueError("roi_feather must be finite and between 0 and 0.5")
    if not str(spec).strip():
        return None
    try:
        x0, y0, x1, y1 = (float(v.strip()) for v in str(spec).split(","))
    except ValueError as exc:
        raise ValueError("query_roi must be x0,y0,x1,y1 in normalized target coordinates") from exc
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or not (
            0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("query_roi requires 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


def _roi_weights(positions, roi, feather):
    """Map actual H3 spatial coordinates to normalized DiT patch centers.

    H3 RoPE coordinates are area-normalized, not pixel coordinates. Rank each
    spatial axis instead of assuming a square grid or flattening order. The
    target grid includes native patch padding. No latent/frame conversion.
    Four nonzero weight levels bound masked calls to four per selected slice
    (before query chunking), with no query-by-key bias allocation.
    """
    coordinates = []
    for axis in (2, 1):  # x, y
        values, ranks = torch.unique(positions[:, axis], sorted=True, return_inverse=True)
        coordinates.append((ranks.to(torch.float64) + 0.5) / values.numel())
    x, y = coordinates
    x0, y0, x1, y1 = roi
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    if feather == 0:
        return inside.to(torch.float32)
    # Feather inward on each axis, as a fraction of that rectangle's extent.
    wx = torch.minimum(x - x0, x1 - x) / ((x1 - x0) * feather)
    wy = torch.minimum(y - y0, y1 - y) / ((y1 - y0) * feather)
    w = torch.minimum(wx, wy).clamp(0, 1)
    w = w.square() * (3 - 2 * w)  # smoothstep, then nearest quarter
    return (w.mul(4).round().div(4) * inside).to(torch.float32)


def _logit_maps(layout, groups, motion, S, roi=None, feather=0.15, device=None):
    """Partition queries by time slice; bias is constant across each partition."""
    motion = sorted({t for t in motion if 0 <= t < len(groups)})
    spans = []
    cursor = 0
    for t in motion:
        a, b = groups[t]
        if cursor < a:
            spans.append((cursor, a, None))
        spans.append((a, b, t))
        cursor = b
    if cursor < S:
        spans.append((cursor, S, None))
    refs = [(int(a), int(b)) for a, b, kind in layout.segments if kind == "ref_img"]
    maps = {"motion": motion, "spans": spans, "groups": groups, "refs": refs}
    if roi is not None and motion:
        selected = torch.zeros(S, dtype=torch.bool)
        query_groups = []
        # position_ids is CPU metadata in native PackedLayout. Only compact
        # index tensors live on the execution device, scoped to this forward.
        for t in motion:
            a, b = groups[t]
            weights = _roi_weights(layout.position_ids[a:b].detach().cpu(), roi, feather)
            for level in (0.25, 0.5, 0.75, 1.0):
                rows = torch.nonzero(weights == level).flatten() + a
                if rows.numel():
                    selected[rows] = True
                    query_groups.append((t, level, rows.to(device=device)))
        count = int(selected.sum())
        if count == 0:
            raise ValueError("query_roi selects no DiT patch centers with nonzero weight; enlarge the ROI or reduce roi_feather")
        maps["query_groups"] = query_groups
        maps["selected_count"] = count
        maps["unselected"] = (torch.nonzero(~selected).flatten().to(device=device)
                              if count * 4 >= S else None)
    return maps


class LogitBiasAttention:
    """Pre-softmax additive bias, motion rows only.
       score(motion row, ref column)     += b_ref
       score(motion row, adjacent-frame column) -= b_nb    (surgical; self & far untouched)
    Non-motion rows use native attention without a mask. Optional
    V-side ref_gain composes on top (applied in-place before attention).
    All rows use the native ComfyUI dispatcher; biased rows pass an additive mask."""

    def __init__(self, attn, ref_rows, gain, maps_holder, b_ref, b_nb):
        self.attn = attn
        self.ref_rows = ref_rows
        self.gain = float(gain)
        self.maps_holder = maps_holder
        self.b_ref = float(b_ref)
        self.b_nb = float(b_nb)

    def _qkv(self, x, rope_freqs):
        a = self.attn
        s = x.shape[0]
        q, k, v = a.qkv_proj(x).split(a.heads * a.head_dim, dim=-1)
        v = v.view(s, a.heads, a.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, a.heads, a.head_dim)
            k = k.view(1, s, a.heads, a.head_dim)
            qw = comfy.model_management.cast_to(a.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(a.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if comfy.model_management.in_training:
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=a.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=a.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = a.q_norm(q.view(s, a.heads, a.head_dim))
            k = a.k_norm(k.view(s, a.heads, a.head_dim))
        if self.gain != 1.0 and self.ref_rows is not None and self.ref_rows.numel():
            rows = self.ref_rows.to(v.device)
            v.index_copy_(0, rows, v.index_select(0, rows).mul_(self.gain))
        return q, k, v

    def __call__(self, x, rope_freqs=None, transformer_options={}):
        q, k, v = self._qkv(x, rope_freqs)
        return self._body(self.attn, q, k, v, self.maps_holder["maps"], transformer_options)

    def _attend(self, q, k, v, mask, transformer_options):
        if mask is None or not self.maps_holder.get("pytorch_mask", False):
            try:
                return _m.optimized_attention(
                    _m.AttentionTensorContainer(q),
                    _m.AttentionTensorContainer(k),
                    _m.AttentionTensorContainer(v),
                    self.attn.heads, preferred_attention=self.attn.comfy_attention, mask=mask,
                    skip_reshape=True, transformer_options=transformer_options)
            except NotImplementedError:
                if mask is None:
                    raise
                # Some xFormers builds have no masked kernel for Blackwell.
                # Preserve the bias using ComfyUI's SDPA backend for this forward.
                self.maps_holder["pytorch_mask"] = True
        return attention_pytorch(
            _m.AttentionTensorContainer(q),
            _m.AttentionTensorContainer(k),
            _m.AttentionTensorContainer(v),
            self.attn.heads, mask=mask, skip_reshape=True, transformer_options=transformer_options)

    def _body(self, a, q, k, v, maps, transformer_options):
        q4 = q.transpose(0, 1).unsqueeze(0)
        k4 = k.transpose(0, 1).unsqueeze(0)
        v4 = v.transpose(0, 1).unsqueeze(0)
        if maps is None or not maps["motion"]:
            out = self._attend(q4, k4, v4, None, transformer_options)
            return a.out_proj(out.squeeze(0))
        if "query_groups" in maps:
            return self._roi_body(a, q4, k4, v4, maps, transformer_options)

        s = q.shape[0]
        spans = maps["spans"]
        motion_rows = sum(stop - start for start, stop, t in spans if t is not None)
        if motion_rows * 4 < s:
            # Preserve full-query fast/sparse dispatch when only a few rows change.
            out = self._attend(q4, k4, v4, None, transformer_options).squeeze(0)
            spans = [(start, stop, t) for start, stop, t in spans if t is not None]
        else:
            out = q.new_empty((s, a.heads * a.head_dim))
        # Each time slice has the same key bias for every query and head.
        # Broadcast one S-element vector, never allocate an S-by-S mask.
        ref_bias = q.new_zeros((1, 1, 1, s))
        for start, stop in maps["refs"]:
            ref_bias[..., start:stop] = self.b_ref
        for start, stop, t in spans:
            bias = None
            if t is not None:
                bias = ref_bias.clone()
                for neighbor in (t - 1, t + 1):
                    if 0 <= neighbor < len(maps["groups"]):
                        ka, kb = maps["groups"][neighbor]
                        bias[..., ka:kb] -= self.b_nb
            for first in range(start, stop, 4096):
                last = min(first + 4096, stop)
                part = self._attend(q4[:, :, first:last], k4, v4, bias, transformer_options)
                out[first:last].copy_(part.squeeze(0))
        return a.out_proj(out)

    def _roi_body(self, a, q, k, v, maps, transformer_options):
        """Gather equal-weight queries, attend to all keys, scatter in order."""
        s = q.shape[2]
        if maps["selected_count"] * 4 < s:
            out = self._attend(q, k, v, None, transformer_options).squeeze(0)
        else:
            out = q.new_empty((s, a.heads * a.head_dim))

        def attend_rows(rows, bias):
            for first in range(0, rows.numel(), 4096):
                chunk = rows[first:first + 4096]
                queries = q.index_select(2, chunk)
                part = self._attend(queries, k, v, bias, transformer_options)
                out.index_copy_(0, chunk, part.squeeze(0))

        if maps["unselected"] is not None:
            attend_rows(maps["unselected"], None)
        # One broadcast key vector per time/weight group; never S x S.
        bias = q.new_zeros((1, 1, 1, s))
        for t, weight, rows in maps["query_groups"]:
            bias.zero_()
            for start, stop in maps["refs"]:
                bias[..., start:stop] = self.b_ref * weight
            for neighbor in (t - 1, t + 1):
                if 0 <= neighbor < len(maps["groups"]):
                    start, stop = maps["groups"][neighbor]
                    bias[..., start:stop] -= self.b_nb * weight
            attend_rows(rows, bias)
        return a.out_proj(out)


# Preserve the existing dense-block estimate, now applied at sampling preparation.
_DENSE_BYTES_PER_TOKEN = 34048 * 2
_DENSE_RESERVE_MARGIN = 1.15


def _aimdo_headroom(value):
    try:
        import comfy_aimdo.control as ctl
        ctl.lib.set_simple_vram_headroom(value)
    except Exception as exc:
        print("[H3MotionRefSteer] aimdo headroom not set: %s: %s" % (type(exc).__name__, exc), flush=True)


def _prepare_sampling_with_headroom(executor, model, noise_shape, *args, **kwargs):
    if len(noise_shape) != 5:
        return executor(model, noise_shape, *args, **kwargs)
    batch, _, frames, height, width = noise_shape
    tokens = batch * frames * ((height + 1) // 2) * ((width + 1) // 2)
    want = int(tokens * _DENSE_BYTES_PER_TOKEN * _DENSE_RESERVE_MARGIN)
    previous = comfy.model_management.EXTRA_RESERVED_VRAM
    if want <= previous:
        return executor(model, noise_shape, *args, **kwargs)
    try:
        comfy.model_management.EXTRA_RESERVED_VRAM = want
        _aimdo_headroom(want)
        return executor(model, noise_shape, *args, **kwargs)
    finally:
        comfy.model_management.EXTRA_RESERVED_VRAM = previous
        _aimdo_headroom(previous)


class H3MotionRefSteer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "motion_tokens": ("STRING", {"default": "", "placeholder": "e.g. 89-92 (live_detect=off; blank disables logit steering)"}),
                "ref_gain": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 6.0, "step": 0.1}),
                "gain_blocks": ("STRING", {"default": "0-49"}),
            },
            "optional": {
                "live_detect": (["auto", "off"], {"default": "auto"}),
                "sensitivity": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 3.0, "step": 0.1}),
                "logit_ref": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 6.0, "step": 0.1}),
                "logit_nb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 6.0, "step": 0.1}),
                "logit_blocks": ("STRING", {"default": "0-49"}),
                "query_roi": ("STRING", {"default": "", "tooltip": "Optional target rectangle x0,y0,x1,y1 in 0..1 coordinates (left,top,right,bottom). Blank = whole time slice. Applies only to logit biases; does not track a face or crop reference keys."}),
                "roi_feather": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.5, "step": 0.05,
                                          "tooltip": "Inward feather as a fraction of ROI width/height, rounded to weights 0,.25,.5,.75,1. Ignored for blank ROI. 0 = hard rectangle."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "minimax_h3/steering"
    DESCRIPTION = ("Reference V gain plus reference-key and adjacent-frame logit biases on motion time slices. "
                   "Optional query_roi restricts logit biases to a target rectangle with feathered edges. "
                   "Live detection reads model features during sampling; off uses motion_tokens. "
                   "Memory headroom is estimated from the actual sampling shape. Connect the original latent directly to the sampler.")

    def patch(self, model, motion_tokens, ref_gain, gain_blocks, live_detect="auto", sensitivity=1.0,
              logit_ref=0.0, logit_nb=0.0, logit_blocks="0-49", query_roi="", roi_feather=0.15):
        roi = _parse_roi(query_roi, roi_feather)
        logit_active = logit_ref > 0.0 or logit_nb > 0.0
        live = live_detect == "auto" and logit_active
        motion = None
        if logit_active and not live:
            motion = sorted({t for a, b in _parse_ranges(motion_tokens) for t in range(a, b + 1)})
            logit_active = bool(motion)
        if ref_gain == 1.0 and not logit_active:
            return (model,)

        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING,
                               "h3_motion_ref_steer_memory", _prepare_sampling_with_headroom)
        gain_ids = set(_parse_blocks(gain_blocks)) if ref_gain != 1.0 else set()
        logit_ids = set(_parse_blocks(logit_blocks)) if logit_active else set()
        dm = model.get_model_object("diffusion_model")

        def forward_scope(executor, *args, **kwargs):
            # One scratch per denoiser call, shared by its blocks and dropped even
            # on an interrupted step. Released outside the allocation plan.
            global _RUNTIME
            state = _RUNTIME = {}
            _log("forward begin %s" % _alloc_stats())
            try:
                return executor(*args, **kwargs)
            finally:
                with comfy.model_prefetch.pause_malloc_graph():
                    state.clear()
                _RUNTIME = None
                _log("forward end %s" % _alloc_stats())

        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                               "h3_motion_ref_steer", forward_scope)

        def make_patch(prev, block_i):
            def patch_fn(args, extra):
                if _DBG and block_i == 0:
                    print("[H3MotionRefSteer] fwd mem alloc=%.2fG reserved=%.2fG peak=%.2fG" % (
                        torch.cuda.memory_allocated() / 2**30,
                        torch.cuda.memory_reserved() / 2**30,
                        torch.cuda.max_memory_allocated() / 2**30), flush=True)
                a2 = args
                state = _RUNTIME
                if state is None:
                    state = {}
                layout = args["layout"]
                if _DBG > 1:
                    _log("block %d in img=%s %s" % (block_i, tuple(args["img"].shape), _alloc_stats()))
                if state.get("layout") is not layout:
                    state.clear()
                    state["layout"] = layout
                    rows = _ref_rows(layout)
                    with comfy.model_prefetch.pause_malloc_graph():
                        state["ref_rows"] = rows.to(args["img"].device) if rows is not None else None
                mo = motion
                bias = logit_active and block_i in logit_ids
                if live and bias:
                    if "motion" not in state:
                        state["motion"] = _live_motion(args["img"], layout, sensitivity)
                    mo = state["motion"]
                rr = state["ref_rows"]
                gain = ref_gain if block_i in gain_ids else 1.0
                has_refs = rr is not None and rr.numel() > 0
                bias = bias and bool(mo) and (logit_nb > 0.0 or (has_refs and logit_ref > 0.0))
                if bias or (has_refs and gain != 1.0):
                    holder = state
                    if bias:
                        if "maps" not in state:
                            im = args["img"]
                            S = int(im.shape[-2] if im.dim() == 3 else im.shape[0])
                            groups = _video_layout(layout)
                            with comfy.model_prefetch.pause_malloc_graph():
                                state["maps"] = (_logit_maps(layout, groups, mo, S, roi, roi_feather, im.device)
                                                 if groups is not None else None)
                    else:
                        # V-gain only: no bias maps, _body takes the unmasked native path.
                        holder = {"maps": None}
                    a2 = dict(a2)
                    a2["attention"] = LogitBiasAttention(dm.blocks[block_i].attn, rr, gain,
                                                         holder, logit_ref, logit_nb)
                    if _DBG > 1 or block_i == 0:
                        _log("block %d steer gain=%.2f motion=%s ref_rows=%d maps=%s" % (
                            block_i, gain, mo, rr.numel() if has_refs else 0, state.get("maps") is not None))
                if prev is not None:
                    return prev(a2, extra)
                return extra["original_block"](a2)
            return patch_fn

        for i in sorted(gain_ids | logit_ids):
            to = m.model_options.get("transformer_options", {})
            prev = to.get("patches_replace", {}).get("dit", {}).get(("double_block", i))
            m.set_model_patch_replace(make_patch(prev, i), "dit", "double_block", i)
        _log("patch backend=native-mask live=%s ref_gain=%.2f gain_blocks=%s logit_ref=%.2f logit_nb=%.2f "
             "logit_blocks=%s motion=%s" % (live, ref_gain, gain_blocks, logit_ref, logit_nb,
                                            logit_blocks, "live" if live else motion))
        print("[H3MotionRefSteer] native-mask on: ref_gain=%.2f gain_blocks=%s "
              "logit_ref=%.2f logit_nb=%.2f logit_blocks=%s motion=%s query_roi=%s roi_feather=%.2f"
              % (ref_gain, gain_blocks, logit_ref, logit_nb, logit_blocks,
                 "live" if live else (motion if motion is not None else "-"),
                 roi if roi is not None else "whole slice", roi_feather))
        return (m,)


NODE_CLASS_MAPPINGS = {"H3MotionRefSteer": H3MotionRefSteer}
NODE_DISPLAY_NAME_MAPPINGS = {"H3MotionRefSteer": "H3 Motion Ref-Steer"}
