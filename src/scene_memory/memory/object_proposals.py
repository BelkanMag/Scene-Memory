import numpy as np
from scene_memory.memory.object_memory import ObjectObservation
from scene_memory.geometry.transforms import transform_points

def extract_points_from_3d_roi(
    points_world, bbox_min, bbox_max
):
    inside = np.all((points_world >= bbox_min) & (points_world <= bbox_max), axis=1)
    return points_world[inside]

def build_object_observation(
    object_points, frame_idx, voxel_map,
    feature = None,
):
    if len(object_points) == 0:
        return None
    voxels = voxel_map.world_to_voxel(object_points)
    unique_voxels = np.unique(voxels, axis=0)
    voxel_keys = {
    tuple(int(value) for value in index)
    for index in unique_voxels
    }
    return ObjectObservation(object_points, frame_idx, np.mean(object_points, axis=0), np.min(object_points, axis=0), np.max(object_points, axis=0), voxel_keys, feature)

def extract_object_observations(
    points_world, rois:list[tuple[np.ndarray, np.ndarray]],
    frame_idx, voxel_map, *,
    min_object_points,
)->list[ObjectObservation]:
    observations = []

    for bbox_min, bbox_max in rois:
        object_points = extract_points_from_3d_roi(
            points_world, bbox_min, bbox_max
        )

        if len(object_points) < min_object_points:
            continue

        observation = build_object_observation(
            object_points,
            frame_idx,
            voxel_map,
        )
        observations.append(observation)

    return observations

def observations_from_masks(
    frame,
    candidates,
    voxel_map,
    *,
    min_object_points=50,
    max_depth=None,
    depth_gap=None,
    min_depth_layer_fraction=0.70,
) -> tuple[list[ObjectObservation], list[dict]]:
    """
    Returns:
      observations: list[ObjectObservation]
      sources: source information with same order of observations
    """
    observations = []
    sources = []

    for candidate in candidates:
        mask = candidate["mask"]

        valid = (
            mask
            & np.isfinite(frame.depth)
            & (frame.depth > 0)
        )

        if max_depth is not None:
            valid &= frame.depth <= max_depth

        v, u = np.nonzero(valid)
        raw_point_count = len(u)
        if raw_point_count < min_object_points:
            continue

        z = frame.depth[v, u]

        if depth_gap is not None:
            keep = dominant_depth_indices(
                z,
                max_gap=depth_gap,
                min_fraction=min_depth_layer_fraction,
            )
            if keep is None or len(keep) < min_object_points:
                continue

            v, u, z = v[keep], u[keep], z[keep]

        x = (u - frame.K[0, 2]) * z / frame.K[0, 0]
        y = (v - frame.K[1, 2]) * z / frame.K[1, 1]

        points_camera = np.column_stack([x, y, z])
        points_world = transform_points(points_camera, frame.T_wc)

        if len(points_world) < min_object_points:
            continue

        observation = build_object_observation(points_world, frame.frame_id, voxel_map)
        observations.append(observation)

        source = {}
        source["frame_id"] = frame.frame_id
        source["candidate_id"] = candidate["candidate_id"]
        source["bbox_xyxy"] = candidate["bbox_xyxy"]
        source["valid_point_count"] = len(points_world)
        sources.append(source)

    return observations, sources

def dominant_depth_indices(z, *, max_gap, min_fraction):
    """Return indices of main depth layer in original z array."""
    order = np.argsort(z)
    sorted_z = z[order]
    split_at = np.flatnonzero(np.diff(sorted_z) > max_gap) + 1
    groups = np.split(order, split_at)

    largest = max(groups, key=len)
    if len(largest) / len(z) < min_fraction:
        return None

    return largest
