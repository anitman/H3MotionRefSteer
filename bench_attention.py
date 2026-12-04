import os
import math
import logging
import sys
import time
from types import SimpleNamespace

from test_attention import node, torch
from comfy.ldm.modules import attention

logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
log = logging.getLogger(__name__)
torch.manual_seed(123)
device = 'cuda'
heads, dim, length = 42, 128, int(os.environ.get('H3MS_BENCH_TOKENS', '4096'))
q, k, v = [torch.randn(length, heads, dim, device=device, dtype=torch.bfloat16) for _ in range(3)]
video_start = length // 4
frame_rows = (length - video_start) // 6
layout = SimpleNamespace(segments=[(0, 128, 'text'), (128, video_start, 'ref_img'), (video_start, length, 'video')])
groups = [(video_start + t * frame_rows, video_start + (t + 1) * frame_rows) for t in range(6)]
maps = node._logit_maps(layout, groups, [1, 4], length)
# Rectangular target metadata, same Q/K/V and segment lengths as the legacy
# benchmark. The remainder after the six complete slices stays unselected.
height = math.isqrt(frame_rows)
while frame_rows % height:
    height -= 1
width = frame_rows // height
layout.position_ids = torch.zeros(length, 3, dtype=torch.float64)
frame, _ = node._m._frame_grid(height * 2, width * 2)
for t, (start, stop) in enumerate(groups):
    layout.position_ids[start:stop, 0] = node._m._video_t_grid(6, 10)[t]
    layout.position_ids[start:stop, 1:] = frame
roi_maps = node._logit_maps(layout, groups, [1, 4], length, (.25, .25, .75, .75), .25, device)
dense_roi_maps = node._logit_maps(layout, groups, list(range(6)), length, (0, 0, 1, 1), .25, device)
log.info('torch %s gpu %s tokens %d', torch.__version__, torch.cuda.get_device_name(), length)
log.info('ROI selected queries %d dense ROI %d', roi_maps['selected_count'], dense_roi_maps['selected_count'])
attn = SimpleNamespace(heads=heads, head_dim=dim, comfy_attention=node._m.ComfyAttention(), out_proj=lambda x: x)
patch = node.LogitBiasAttention(attn, None, 1, {'maps': maps}, 1.0, 0.5)
patch._qkv = lambda x, rope: (q, k, v)
backends = [('pytorch', attention.attention_pytorch), ('kitchen_int8', attention.attention_comfy_kitchen_int8),
            ('xformers', attention.attention_xformers)]
references = {}
for name, backend in backends:
    attn.comfy_attention.function = backend
    for case, case_maps in [('plain', None), ('whole_slice', maps), ('roi_soft', roi_maps), ('roi_dense', dense_roi_maps)]:
        # A backend fallback belongs to this forward/case, never another backend.
        patch.maps_holder = {'maps': case_maps}
        for _ in range(2):
            out = patch(q)
        torch.cuda.synchronize()
        del out
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        for _ in range(3):
            out = patch(q)
            del out
        torch.cuda.synchronize()
        log.info('%s %s ms %.2f extra_peak_MiB %.2f', name, case, (time.perf_counter()-start)*1000/3,
                 (torch.cuda.max_memory_allocated()-base)/2**20)
        result = patch(q)
        if name == 'pytorch':
            references[case] = result.float()
        else:
            reference = references[case]
            diff = (result.float() - reference).square().mean().sqrt()
            log.info('%s %s vs pytorch relative RMS %.6f', name, case,
                     float(diff / reference.square().mean().sqrt()))
        del result
