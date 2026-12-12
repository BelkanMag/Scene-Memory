from scene_memory.memory.object_association import integrate_observations
from scene_memory.memory.object_memory import TemporalMemoryManager
from scene_memory.memory.object_visibility import has_free_space_evidence, visible_voxel_keys


class ObjectMemoryPipeline:
    def __init__(self, memory, *, missing_count_threshold=3, missing_confidence_threshold=0.3):
        self.memory = memory
        self.manager = TemporalMemoryManager(
            memory,
            missing_count_threshold=missing_count_threshold,
            missing_confidence_threshold=missing_confidence_threshold,
        )

    def process_frame(
        self,
        frame_id,
        observations,
        verified_absent_ids,
        max_centroid_distance=0.5,
        min_voxel_coverage=0.85,
        *,
        mode="geo",
        min_cosine_similarity=0.65,
    ):
        observed_ids = integrate_observations(
            self.memory,
            observations,
            max_centroid_distance=max_centroid_distance,
            min_voxel_coverage=min_voxel_coverage,
            mode=mode,
            min_cosine_similarity=min_cosine_similarity,
        )
        self.manager.update_frame(frame_id, set(observed_ids), verified_absent_ids)
        return observed_ids

    def process_rgbd_frame(
        self,
        frame,
        observations,
        *,
        max_centroid_distance=0.5,
        min_voxel_coverage=0.85,
        min_voxel_iou=0.25,
        mode="geo",
        min_cosine_similarity=0.75,
        depth_margin_m=0.1,
        min_valid_pixels=50,
        min_free_fraction=0.7,
        voxel_map=None,
        trace=None,
        temporal_trace=None,
    ):
        visible_voxels_by_id = None
        if voxel_map is not None:
            visible_voxels_by_id = {
                record.object_id: visible_voxel_keys(
                    record.voxel_keys, frame, voxel_map, depth_tolerance_m=0.05
                )
                for record in self.memory.get_all_objects()
            }

        observed_ids = integrate_observations(
            self.memory,
            observations,
            max_centroid_distance=max_centroid_distance,
            min_voxel_coverage=min_voxel_coverage,
            min_voxel_iou=min_voxel_iou,
            min_cosine_similarity=min_cosine_similarity,
            mode="feature",
            visible_voxels_by_id=visible_voxels_by_id,
            trace=trace,
        )
        observed_set = set(observed_ids)

        verified_absent_ids = {
            record.object_id
            for record in self.memory.get_all_objects()
            if record.object_id not in observed_set
            and has_free_space_evidence(
                record.last_points_world,
                frame,
                depth_margin_m=depth_margin_m,
                min_valid_pixels=min_valid_pixels,
                min_free_fraction=min_free_fraction,
            )
        }

        self.manager.update_frame(frame.frame_id, observed_set, verified_absent_ids)
        if temporal_trace is not None:
            temporal_trace(frame.frame_id, observed_set, verified_absent_ids, self.memory.get_all_objects())
        return observed_ids
