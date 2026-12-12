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
