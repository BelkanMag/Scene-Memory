import numpy as np
from scene_memory.geometry.transforms import transform_points, invert_transform

def has_free_space_evidence(
    points_world,
    frame,
    *,
    depth_margin_m=0.1,
    min_valid_pixels=50,
    min_free_fraction=0.7,
):
    """Check whether current depth rays pass through the last observed surface."""
    if points_world is None or len(points_world) == 0:
        return False

    points_camera = transform_points(points_world, invert_transform(frame.T_wc))
    in_front = np.isfinite(points_camera).all(axis=1) & (points_camera[:, 2] > 0)
    x, y, z = points_camera[in_front].T
    u = np.rint(x * frame.K[0, 0] / z + frame.K[0, 2])
    v = np.rint(y * frame.K[1, 1] / z + frame.K[1, 2])

    height, width = frame.depth.shape
    within = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u = u[within].astype(np.intp)
    v = v[within].astype(np.intp)

    old_depth = np.full((height, width), np.inf, dtype=np.float64)
    np.minimum.at(old_depth, (v, u), z[within])

    valid = np.isfinite(old_depth) & np.isfinite(frame.depth) & (frame.depth > 0)
    delta = frame.depth[valid] - old_depth[valid]
    valid_count = delta.size
    if valid_count == 0 or valid_count < min_valid_pixels:
        return False

    free_count = np.count_nonzero(delta > depth_margin_m)
    return free_count / valid_count >= min_free_fraction

def visible_voxel_keys(voxel_keys, frame, voxel_map, *, depth_tolerance_m):
    if len(voxel_keys) == 0:
        return set()

    keys = np.asarray(list(voxel_keys), dtype=np.intp)
    centers = voxel_map.voxel_to_world(keys)
    camera = transform_points(centers, invert_transform(frame.T_wc))

    in_front = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
    x, y, z = camera[in_front].T
    keys = keys[in_front]

    u = np.rint(x * frame.K[0, 0] / z + frame.K[0, 2])
    v = np.rint(y * frame.K[1, 1] / z + frame.K[1, 2])
    height, width = frame.depth.shape
    within = (u >= 0) & (u < width) & (v >= 0) & (v < height)

    u = u[within].astype(np.intp)
    v = v[within].astype(np.intp)
    measured_depth = frame.depth[v, u]

    valid = np.isfinite(measured_depth) & (measured_depth > 0)
    visible = valid & (np.abs(measured_depth - z[within]) <= depth_tolerance_m)
    return {tuple(key) for key in keys[within][visible].tolist()}
