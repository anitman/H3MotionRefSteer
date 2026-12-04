"""Run against a node file with H3MS_NODE_PATH; no model weights are loaded."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch as mock_patch

os.environ['H3MS_DEBUG'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from comfy.ldm.modules.attention import attention_pytorch

torch.set_grad_enabled(False)
node_path = Path(os.environ.get('H3MS_NODE_PATH', str(Path(__file__).with_name('nodes.py'))))
spec = importlib.util.spec_from_file_location('h3ms_test_node', node_path)
node = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.device = os.environ.get('H3MS_TEST_DEVICE', 'cpu')
        self.q, self.k, self.v = [torch.randn(22, 2, 16, device=self.device) for _ in range(3)]
        self.layout = SimpleNamespace(segments=[(0, 2, 'text'), (2, 6, 'ref_img'), (6, 22, 'video')])
        self.groups = [(6, 10), (10, 14), (14, 18), (18, 22)]
        self.attn = SimpleNamespace(heads=2, head_dim=16, comfy_attention=node._m.ComfyAttention(), out_proj=lambda x: x)
        self.attn.comfy_attention.function = attention_pytorch

    def output(self, motion, ref, nb):
        maps = node._logit_maps(self.layout, self.groups, motion, 22)
        holder = {'maps': maps}
        patch = node.LogitBiasAttention(self.attn, torch.arange(2, 6), 1, holder, ref, nb)
        patch._qkv = lambda x, rope: (self.q, self.k, self.v)
        return patch(self.q)

    def expected(self, motion, ref, nb):
        scores = torch.einsum('ihd,jhd->hij', self.q, self.k) / 4
        for t in motion:
            a, b = self.groups[t]
            scores[:, a:b, 2:6] += ref
            for neighbor in (t - 1, t + 1):
                if 0 <= neighbor < len(self.groups):
                    ka, kb = self.groups[neighbor]
                    scores[:, a:b, ka:kb] -= nb
        return torch.einsum('hij,jhd->ihd', scores.softmax(-1), self.v).reshape(22, 32)

    def test_disabled_matches_plain_attention(self):
        torch.testing.assert_close(self.output([], 0, 0), self.expected([], 0, 0), atol=2e-6, rtol=2e-5)

    def test_reference_bias_survives_unavailable_flex(self):
        torch.testing.assert_close(self.output([1], 1.3, 0), self.expected([1], 1.3, 0), atol=2e-6, rtol=2e-5)

    def test_neighbor_bias_survives_unavailable_flex(self):
        torch.testing.assert_close(self.output([1], 0, 0.8), self.expected([1], 0, 0.8), atol=2e-6, rtol=2e-5)

    def test_multiple_motion_groups_and_boundaries(self):
        torch.testing.assert_close(self.output([0, 2, 3], 1.3, 0.8), self.expected([0, 2, 3], 1.3, 0.8), atol=2e-6, rtol=2e-5)

    def test_bias_changes_only_selected_queries(self):
        plain = self.output([], 0, 0)
        biased = self.output([1], 1.3, 0.8)
        torch.testing.assert_close(biased[:10], plain[:10], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(biased[14:], plain[14:], atol=2e-6, rtol=2e-5)
        self.assertGreater(float((biased[10:14] - plain[10:14]).abs().max()), 0.1)

    def test_native_override_receives_broadcast_mask(self):
        calls = []

        def override(func, q, k, v, heads, mask=None, **kwargs):
            calls.append(None if mask is None else tuple(mask.shape))
            return attention_pytorch(q, k, v, heads, mask=mask, **kwargs)

        maps = node._logit_maps(self.layout, self.groups, [1], 22)
        steering = node.LogitBiasAttention(self.attn, None, 1, {'maps': maps}, 1.3, 0.8)
        steering._qkv = lambda x, rope: (self.q, self.k, self.v)
        out = steering(self.q, transformer_options={'optimized_attention_override': override})
        self.assertIn((1, 1, 1, 22), calls)
        torch.testing.assert_close(out, self.expected([1], 1.3, 0.8), atol=2e-6, rtol=2e-5)

    def test_gain_one_matches_native_h3_attention(self):
        attn = node._m.Attention(32, 2, 16, 1e-6, device=self.device, operations=torch.nn)
        attn.comfy_attention.function = attention_pytorch
        x = torch.randn(22, 32, device=self.device)
        steering = node.LogitBiasAttention(attn, torch.arange(2, 6), 1, {'maps': None}, 0, 0)
        torch.testing.assert_close(steering(x), attn(x), atol=2e-6, rtol=2e-5)

    def test_unsupported_mask_backend_preserves_bias(self):
        def unsupported_mask(*args, **kwargs):
            if kwargs.get('mask') is not None:
                raise NotImplementedError('No masked kernel on this device')
            return attention_pytorch(*args, **kwargs)

        self.attn.comfy_attention.function = unsupported_mask
        torch.testing.assert_close(self.output([0, 2, 3], 1.3, 0.8), self.expected([0, 2, 3], 1.3, 0.8), atol=2e-6, rtol=2e-5)

    def test_reference_gain_preserves_qk_and_nonreference_values(self):
        attn = node._m.Attention(32, 2, 16, 1e-6, device=self.device, operations=torch.nn)
        x = torch.randn(22, 32, device=self.device)
        steering = node.LogitBiasAttention(attn, torch.arange(2, 6), 1, {'maps': None}, 0, 0)
        q, k, v = steering._qkv(x, None)
        steering.gain = 1.5
        q2, k2, v2 = steering._qkv(x, None)
        torch.testing.assert_close(q2, q)
        torch.testing.assert_close(k2, k)
        torch.testing.assert_close(v2[2:6], v[2:6] * 1.5)
        torch.testing.assert_close(v2[:2], v[:2])
        torch.testing.assert_close(v2[6:], v[6:])

    def test_manual_motion_without_latent_port(self):
        replacements = {}
        model = SimpleNamespace(
            model_options={}, clone=lambda: model,
            get_model_object=lambda key: SimpleNamespace(blocks=[SimpleNamespace(attn=self.attn)]),
            add_wrapper_with_key=lambda *args: None,
            set_model_patch_replace=lambda fn, kind, name, index: replacements.update({index: fn}))
        result = node.H3MotionRefSteer().patch(
            model, '1', 1, '0', live_detect='off',
            logit_ref=1, logit_nb=0.5, logit_blocks='0')
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], model)
        positions = torch.zeros(22, 3)
        for t, (a, b) in enumerate(self.groups):
            positions[a:b, 0] = t
        self.layout.position_ids = positions
        captured = replacements[0]({'layout': self.layout, 'img': self.q.reshape(22, 32)},
                                   {'original_block': lambda args: args})
        self.assertIsInstance(captured['attention'], node.LogitBiasAttention)
        self.assertEqual(captured['attention'].maps_holder['maps']['motion'], [1])

    def test_model_only_interface(self):
        schema = node.H3MotionRefSteer.INPUT_TYPES()
        inputs = set(schema['required']) | set(schema.get('optional', {}))
        self.assertFalse(inputs & {'alpha', 'blocks', 'ramp', 'latent'})
        self.assertEqual(node.H3MotionRefSteer.RETURN_TYPES, ('MODEL',))

    def test_sampling_headroom_is_scoped_and_receives_actual_shape(self):
        events = []
        shape = (1, 24, 5, 33, 35)
        sentinel = object()

        def execute(model, received_shape, conds, **kwargs):
            self.assertEqual(received_shape, shape)
            self.assertIs(model, sentinel)
            self.assertTrue(kwargs['force_full_load'])
            self.assertEqual(node.comfy.model_management.EXTRA_RESERVED_VRAM,
                             int(5 * 17 * 18 * node._DENSE_BYTES_PER_TOKEN * node._DENSE_RESERVE_MARGIN))
            return sentinel

        with mock_patch.object(node.comfy.model_management, 'EXTRA_RESERVED_VRAM', 123), mock_patch.object(
                node, '_aimdo_headroom', side_effect=events.append):
            result = node._prepare_sampling_with_headroom(execute, sentinel, shape, {}, force_full_load=True)
            self.assertIs(result, sentinel)
            self.assertEqual(node.comfy.model_management.EXTRA_RESERVED_VRAM, 123)
        self.assertEqual(events[-1], 123)
        self.assertEqual(len(events), 2)

    def test_sampling_headroom_restored_on_failure(self):
        def fail(*args, **kwargs):
            raise RuntimeError('Test load failure')

        events = []
        with mock_patch.object(node.comfy.model_management, 'EXTRA_RESERVED_VRAM', 123), mock_patch.object(
                node, '_aimdo_headroom', side_effect=events.append):
            with self.assertRaisesRegex(RuntimeError, 'Test load failure'):
                node._prepare_sampling_with_headroom(fail, object(), (1, 24, 5, 32, 32), {})
            self.assertEqual(node.comfy.model_management.EXTRA_RESERVED_VRAM, 123)
        self.assertEqual(events[-1], 123)

    def test_disabled_node_returns_original_model(self):
        model = object()
        self.assertEqual(node.H3MotionRefSteer().patch(model, '', 1, '0-49'), (model,))

    def test_native_prepare_sampling_runs_registered_memory_wrapper(self):
        import comfy.sampler_helpers

        model = SimpleNamespace(
            model_options={}, clone=lambda: model,
            get_model_object=lambda key: SimpleNamespace(blocks=[SimpleNamespace(attn=self.attn)]),
            set_model_patch_replace=lambda *args: None)
        model.add_wrapper_with_key = lambda kind, key, fn: node.comfy.patcher_extension.add_wrapper_with_key(
            kind, key, fn, model.model_options, is_model_options=True)
        node.H3MotionRefSteer().patch(model, '1', 1, '0', live_detect='off', logit_ref=1, logit_blocks='0')

        def prepared(received_model, shape, conds, **kwargs):
            self.assertIs(received_model, model)
            self.assertEqual(shape, (1, 24, 5, 32, 32))
            self.assertGreater(node.comfy.model_management.EXTRA_RESERVED_VRAM, 123)
            return 'prepared'

        with mock_patch.object(node.comfy.model_management, 'EXTRA_RESERVED_VRAM', 123), mock_patch.object(
                node, '_aimdo_headroom'), mock_patch.object(comfy.sampler_helpers, '_prepare_sampling', side_effect=prepared):
            result = comfy.sampler_helpers.prepare_sampling(
                model, (1, 24, 5, 32, 32), {}, model_options=model.model_options)
            self.assertEqual(result, 'prepared')
            self.assertEqual(node.comfy.model_management.EXTRA_RESERVED_VRAM, 123)


class RoiTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(321)
        self.device = os.environ.get('H3MS_TEST_DEVICE', 'cpu')
        # Text + reference at a DIFFERENT resolution + stereo audio + target.
        self.layout = node._m.PackedLayout(3, 6, 8, 16, 2, refs=[
            {'kind': 'image', 'latent_h': 4, 'latent_w': 6}])
        self.groups = node._video_layout(self.layout)
        self.s = self.layout.seq_len
        self.q, self.k, self.v = [torch.randn(self.s, 2, 16, device=self.device) for _ in range(3)]
        self.attn = SimpleNamespace(heads=2, head_dim=16, comfy_attention=node._m.ComfyAttention(), out_proj=lambda x: x)
        self.attn.comfy_attention.function = attention_pytorch

    def output(self, motion, roi, feather, ref=0.9, nb=0.7, override=None):
        maps = node._logit_maps(self.layout, self.groups, motion, self.s, roi, feather, self.device)
        steering = node.LogitBiasAttention(self.attn, None, 1, {'maps': maps}, ref, nb)
        steering._qkv = lambda x, rope: (self.q, self.k, self.v)
        options = {'optimized_attention_override': override} if override else {}
        return steering(self.q, transformer_options=options), maps

    def expected(self, motion, weights, ref=0.9, nb=0.7):
        # Independent dense oracle, for this small test only. Weight array is
        # explicit in tests and is not derived from production ROI helpers.
        scores = torch.einsum('ihd,jhd->hij', self.q, self.k) / 4
        weights = torch.tensor(weights, device=self.device)
        for t in motion:
            a, b = self.groups[t]
            for start, stop, kind in self.layout.segments:
                if kind == 'ref_img':
                    scores[:, a:b, start:stop] += weights[None, :, None] * ref
            for neighbor in (t - 1, t + 1):
                if 0 <= neighbor < len(self.groups):
                    ka, kb = self.groups[neighbor]
                    scores[:, a:b, ka:kb] -= weights[None, :, None] * nb
        return torch.einsum('hij,jhd->ihd', scores.softmax(-1), self.v).reshape(self.s, 32)

    def test_hard_rectangle_matches_independent_softmax_and_preserves_outside(self):
        # 4 x 8 target: central two rows, central four columns, only t=1.
        weights = [0] * 8 + [0, 0, 1, 1, 1, 1, 0, 0] * 2 + [0] * 8
        out, maps = self.output([1], (0.25, 0.25, 0.75, 0.75), 0)
        torch.testing.assert_close(out, self.expected([1], weights), atol=2e-6, rtol=2e-5)
        plain = self.expected([], [0] * 32)
        selected = torch.zeros(self.s, dtype=torch.bool, device=self.device)
        for _, _, rows in maps['query_groups']:
            selected[rows] = True
        torch.testing.assert_close(out[~selected], plain[~selected], atol=2e-6, rtol=2e-5)
        self.assertGreater(float((out[selected] - plain[selected]).abs().max()), 0.01)
        self.assertIsNone(maps['unselected'])  # sparse overwrite branch

    def test_feathered_dense_partition_matches_independent_softmax(self):
        # Full 4 x 8 grid, feather=.5: smoothstep of twice the distance to edge.
        # x-center weights round to [0,.25,.75,1,1,.75,.25,0]; y edges to .25.
        weights = ([0, .25, .25, .25, .25, .25, .25, 0]
                   + [0, .25, .75, .75, .75, .75, .25, 0] * 2
                   + [0, .25, .25, .25, .25, .25, .25, 0])
        calls = []

        def override(func, q, k, v, heads, mask=None, **kwargs):
            if mask is not None:
                calls.append(tuple(mask.shape))
            return attention_pytorch(q, k, v, heads, mask=mask, **kwargs)

        out, maps = self.output([0, 1, 2, 3, 4, 5], (0, 0, 1, 1), .5, override=override)
        torch.testing.assert_close(out, self.expected(list(range(6)), weights), atol=2e-6, rtol=2e-5)
        self.assertIsNotNone(maps['unselected'])
        self.assertTrue(calls)
        self.assertEqual(set(calls), {(1, 1, 1, self.s)})
        self.assertTrue(all(rows.device.type == self.device for _, _, rows in maps['query_groups']))

    def test_full_hard_roi_equals_legacy(self):
        roi_out, _ = self.output([0, 2, 5], (0, 0, 1, 1), 0)
        legacy, _ = self.output([0, 2, 5], None, 0)
        torch.testing.assert_close(roi_out, legacy, atol=2e-6, rtol=2e-5)

    def test_layout_mapping_uses_actual_time_boundaries_and_spatial_coordinates(self):
        starts = [float(self.layout.position_ids[a, 0]) for a, _ in self.groups]
        torch.testing.assert_close(torch.tensor(starts) - starts[0],
                                   torch.tensor([0, 1, 5, 9, 13, 17]) * (5 / 3))
        a, b = self.groups[0]
        positions = self.layout.position_ids[a:b]
        expected = torch.tensor([0] * 8 + [0, 0, 1, 1, 1, 1, 0, 0] * 2 + [0] * 8, dtype=torch.float32)
        order = torch.randperm(32)
        actual = node._roi_weights(positions[order], (.25, .25, .75, .75), 0)
        torch.testing.assert_close(actual, expected[order])

    def test_single_spatial_token_and_single_time_slice(self):
        layout = node._m.PackedLayout(1, 1, 2, 2, 0)
        groups = node._video_layout(layout)
        maps = node._logit_maps(layout, groups, [0], layout.seq_len, (0, 0, 1, 1), .15, self.device)
        self.assertEqual(maps['selected_count'], 1)
        self.assertEqual(maps['query_groups'][0][1], 1)

    def test_half_and_full_feather_weights(self):
        layout = node._m.PackedLayout(1, 1, 2, 8, 0)
        a, b = node._video_layout(layout)[0]
        weights = node._roi_weights(layout.position_ids[a:b], (0, 0, 1, 1), .25)
        torch.testing.assert_close(weights, torch.tensor([.5, 1, 1, .5]))

    def test_invalid_and_subtoken_rois_fail_explicitly(self):
        for roi in ('0,0,0,1', '-.1,0,.5,1', '0,1,1,0', 'nan,0,1,1', '0,0,1', '0,0,inf,1'):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                node._parse_roi(roi, .15)
        for feather in (-.1, .6, float('nan'), float('inf')):
            with self.subTest(feather=feather), self.assertRaises(ValueError):
                node._parse_roi('', feather)
        with self.assertRaisesRegex(ValueError, 'no DiT patch centers'):
            self.output([1], (0, 0, .001, .001), 0)
        self.assertIsNone(node._parse_roi(' ', .15))

    def test_zero_bias_and_empty_selection_match_plain(self):
        out, _ = self.output([0, 1, 2, 5], (0, 0, 1, 1), .5, ref=0, nb=0)
        empty, _ = self.output([], (0, 0, 1, 1), .5)
        plain = self.expected([], [0] * 32)
        torch.testing.assert_close(out, plain, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(empty, plain, atol=2e-6, rtol=2e-5)
        model = object()
        self.assertEqual(node.H3MotionRefSteer().patch(model, '1', 1, '0', live_detect='off',
                                                      query_roi='0,0,1,1'), (model,))

    def test_roi_mask_fallback_and_errors(self):
        def unsupported(*args, **kwargs):
            if kwargs.get('mask') is not None:
                raise NotImplementedError('No masked kernel')
            return attention_pytorch(*args, **kwargs)

        self.attn.comfy_attention.function = unsupported
        out, _ = self.output([1], (0, 0, 1, 1), 0)
        torch.testing.assert_close(out, self.expected([1], [1] * 32), atol=2e-6, rtol=2e-5)

        def broken(*args, **kwargs):
            raise RuntimeError('backend failed')

        self.attn.comfy_attention.function = broken
        with self.assertRaisesRegex(RuntimeError, 'backend failed'):
            self.output([1], (0, 0, 1, 1), 0)

    def test_neighbor_only_without_reference_and_forward_cleanup(self):
        replacements, wrappers = {}, {}
        model = SimpleNamespace(
            model_options={}, clone=lambda: model,
            get_model_object=lambda key: SimpleNamespace(blocks=[SimpleNamespace(attn=self.attn)]),
            add_wrapper_with_key=lambda kind, key, fn: wrappers.update({kind: fn}),
            set_model_patch_replace=lambda fn, kind, name, index: replacements.update({index: fn}))
        node.H3MotionRefSteer().patch(model, '1', 1, '0', live_detect='off', logit_nb=.7,
                                     logit_blocks='0', query_roi='.25,.25,.75,.75', roi_feather=0)
        self.layout = node._m.PackedLayout(3, 6, 8, 16, 2)  # no ref_img
        self.groups = node._video_layout(self.layout)
        self.s = self.layout.seq_len
        self.q, self.k, self.v = [t[:self.s] for t in (self.q, self.k, self.v)]
        args = {'layout': self.layout, 'img': self.q.reshape(self.s, 32)}
        scopes = []

        def forward():
            captured = replacements[0](args, {'original_block': lambda a: a})
            attention = captured['attention']
            scopes.append(attention.maps_holder)
            attention._qkv = lambda x, rope: (self.q, self.k, self.v)
            return attention(args['img'])

        scope = wrappers[node.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
        out = scope(forward)
        weights = [0] * 8 + [0, 0, 1, 1, 1, 1, 0, 0] * 2 + [0] * 8
        torch.testing.assert_close(out, self.expected([1], weights, ref=0), atol=2e-6, rtol=2e-5)
        self.assertIsNone(node._RUNTIME)
        self.assertEqual(scopes[0], {})

        def fail():
            forward()
            raise RuntimeError('interrupted')

        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            scope(fail)
        self.assertIsNone(node._RUNTIME)
        self.assertEqual(scopes[1], {})
        self.assertIsNot(scopes[0], scopes[1])

    @torch.inference_mode()
    def test_native_rope_and_shape_are_preserved(self):
        attn = node._m.Attention(32, 2, 16, 1e-6, device=self.device, operations=torch.nn)
        attn.requires_grad_(False)  # native loaded inference weights are frozen
        attn.comfy_attention.function = attention_pytorch
        x = torch.randn(self.s, 32, device=self.device)
        half_angles = torch.randn(self.s, 4, device=self.device)
        rope = node._m.rope_rotation_table(half_angles.repeat(1, 2), x.dtype)
        maps = node._logit_maps(self.layout, self.groups, [1], self.s, (.25, .25, .75, .75), .15, self.device)
        steering = node.LogitBiasAttention(attn, None, 1, {'maps': maps}, 0, 0)
        out = steering(x, rope_freqs=rope)
        torch.testing.assert_close(out, attn(x, rope_freqs=rope), atol=2e-6, rtol=2e-5)
        self.assertEqual(out.shape, x.shape)


if __name__ == '__main__':
    unittest.main()
