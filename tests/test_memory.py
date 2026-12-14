"""Small, deterministic scene-memory tests. No models or cached frames required."""

import unittest

import numpy as np

from scene_memory.mapping.voxel_map import VoxelMap
from scene_memory.memory.frame import RGBDFrame
from scene_memory.memory.mask_deduplication import suppress_nested_masks
from scene_memory.memory.object_memory import ObjectMemory, State
from scene_memory.memory.object_memory_pipeline import ObjectMemoryPipeline
from scene_memory.memory.object_proposals import build_object_observation
from scene_memory.memory.object_visibility import has_free_space_evidence
from scene_memory.memory.static_merge import merge_static_records


def observation(points, frame_id=0, feature=(1, 0)):
    return build_object_observation(
        np.asarray(points, dtype=float), frame_id, VoxelMap(voxel_size=1.0),
        feature=np.asarray(feature, dtype=float),
    )


class DepthFilteringTests(unittest.TestCase):
    def test_cached_mask_keeps_main_layer_and_original_candidate_id(self):
        import tempfile
        from pathlib import Path
        from scripts.preview_cache import load_cached_observations

        depth = np.ones((10, 10))
        depth[7:] = 8.0
        frame = RGBDFrame(frame_id=0, rgb=np.zeros((10, 10, 3), dtype=np.uint8),
                          depth=depth, K=np.eye(3), T_wc=np.eye(4))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "masks.npz"
            np.savez(path, candidate_ids=[2, 7], boxes=[[0, 7, 10, 10], [0, 0, 10, 10]],
                     masks=[depth == 8, depth > 0], features=[[1, 0], [0, 1]])

            def load(**options):
                return load_cached_observations(frame, path, VoxelMap(), **options)

            obs, sources = load()
            self.assertEqual([s["candidate_id"] for s in sources], [7])
            np.testing.assert_equal(obs[0].feature, [0, 1])
            self.assertEqual(len(obs[0].points_world), 70)
            self.assertEqual(obs[0].bbox_max[2], 1.0)
            self.assertEqual(load(depth_gap=None)[0][0].bbox_max[2], 8.0)
            self.assertEqual(load(min_depth_layer_fraction=0.71)[0], [])
            self.assertEqual(len(load(max_depth=3, depth_gap=None)[0][0].points_world), 70)

    def test_cli_overrides_week17_settings(self):
        import argparse
        from scripts.replay import add_inputs, depth_options, read_config

        parser = argparse.ArgumentParser()
        add_inputs(parser)

        def options(*args):
            return depth_options(read_config(parser.parse_args(args)))

        self.assertEqual(options(), dict(depth_gap=0.5, max_depth=None, min_depth_layer_fraction=0.70))
        self.assertEqual(options("--depth-gap", "none", "--max-depth", "6",
                                 "--min-depth-layer-fraction", "0.8"),
                         dict(depth_gap=None, max_depth=6, min_depth_layer_fraction=0.8))
        self.assertIsNone(options("--depth-gap", "none", "--max-depth", "none")["depth_gap"])


class TemporalTests(unittest.TestCase):
    def setUp(self):
        # A planar surface at 1 m projects to 100 distinct pixels.
        v, u = np.indices((10, 10))
        self.surface = np.column_stack((u.ravel() / 10, v.ravel() / 10, np.ones(100)))
        self.frame = RGBDFrame(
            frame_id=0, rgb=np.zeros((10, 10, 3), dtype=np.uint8),
            depth=np.ones((10, 10)), K=np.diag([10.0, 10.0, 1.0]), T_wc=np.eye(4),
        )

    def test_free_space_requires_enough_valid_pixels_and_coverage(self):
        self.frame.depth.flat[:69] = 1.2
        self.assertFalse(has_free_space_evidence(self.surface, self.frame))
        self.frame.depth.flat[69] = 1.2
        self.assertTrue(has_free_space_evidence(self.surface, self.frame))
        self.frame.depth.flat[49:] = np.nan
        self.assertFalse(has_free_space_evidence(self.surface, self.frame))

    def test_out_of_view_is_not_absence(self):
        self.frame.depth.fill(2.0)
        self.frame.T_wc[0, 3] = 3.0
        self.assertFalse(has_free_space_evidence(self.surface, self.frame))

    def test_occlusion_recovery_and_verified_absence(self):
        memory = ObjectMemory()
        pipeline = ObjectMemoryPipeline(memory)

        def step(index, depth, visible=False):
            self.frame.frame_id = index
            self.frame.depth.fill(depth)
            observations = [observation(self.surface, index)] if visible else []
            return pipeline.process_rgbd_frame(self.frame, observations)

        oid, = step(0, 1.0, visible=True)
        record = memory.get_object(oid)
        initial = record.confidence
        step(1, 0.5)
        self.assertEqual(record.state, State.NOT_OBSERVED)
        self.assertEqual((record.missing_count, record.confidence), (0, initial))
        self.assertEqual(step(2, 1.0, visible=True), [oid])
        self.assertEqual((record.state, record.last_seen), (State.PRESENT, 2))
        for count in (1, 2, 3):
            step(2 + count, 2.0)
            self.assertEqual(record.missing_count, count)
            self.assertEqual(record.state, State.MISSING if count == 3 else State.NOT_OBSERVED)


class FusionTests(unittest.TestCase):
    @staticmethod
    def merge(records, single=False):
        return merge_static_records(
            records, min_voxel_iou=0.30, min_cosine_similarity=0.80,
            merge_only_once=single,
        )

    def test_single_pairs_and_transitive_merge(self):
        # A and C are disjoint. Only B links them.
        memory = ObjectMemory()
        for start in (0, 2, 4):
            memory.add_object(observation([(x, 0, 1) for x in range(start, start + 4)]))
        records = memory.get_all_objects()
        single, _, _ = self.merge(records, single=True)
        multi, aliases, _ = self.merge(records)
        self.assertEqual(len(single), 2)
        self.assertEqual(len(multi), 1)
        self.assertEqual(aliases, {1: 0, 2: 0})
        self.assertEqual(len(multi[0].voxel_keys), 8)
        self.assertEqual([len(r.voxel_keys) for r in records], [4, 4, 4])

    def test_appearance_alone_or_overlap_alone_cannot_merge(self):
        memory = ObjectMemory()
        memory.add_object(observation([(0, 0, 1)]))
        memory.add_object(observation([(1, 0, 1)]))
        memory.add_object(observation([(0, 0, 1)], feature=(0, 1)))
        after, aliases, _ = self.merge(memory.get_all_objects())
        self.assertEqual(len(after), 3)
        self.assertEqual(aliases, {})

    def test_nested_masks_must_also_overlap_in_3d(self):
        small = np.zeros((4, 4), dtype=bool)
        small[:2, :2] = True
        sources = [{"mask": small}, {"mask": np.ones_like(small)}]
        near = observation([(0, 0, 1)])
        far = observation([(0, 0, 2)])
        kept, _ = suppress_nested_masks([near, far], sources)
        self.assertEqual(len(kept), 2)
        kept, _ = suppress_nested_masks([near, near], sources)
        self.assertEqual(len(kept), 1)
