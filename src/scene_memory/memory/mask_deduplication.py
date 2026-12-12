"""Suppress smaller masks covered by a larger observation in both 2D and 3D."""

from itertools import combinations

import numpy as np


def suppress_nested_masks(observations, sources, *, min_pixel_coverage=0.90, min_voxel_coverage=0.85):
    """Apply the Week 14 aggressive mask rule within a single frame."""
    masks = [source["mask"] for source in sources]
    areas = [np.count_nonzero(mask) for mask in masks]
    bounds = []
    for mask, area in zip(masks, areas):
        if area:
            rows = np.flatnonzero(mask.any(axis=1))
            cols = np.flatnonzero(mask.any(axis=0))
            bounds.append((rows[0], rows[-1] + 1, cols[0], cols[-1] + 1))
        else:
            bounds.append((0, 0, 0, 0))

    suppressed = set()
    for i, j in combinations(range(len(sources)), 2):
        small, large = (i, j) if areas[i] <= areas[j] else (j, i)
        small_voxels = observations[small].voxel_keys
        if not areas[small] or not small_voxels:
            continue
        sy0, sy1, sx0, sx1 = bounds[small]
        ly0, ly1, lx0, lx1 = bounds[large]
        y0, y1 = max(sy0, ly0), min(sy1, ly1)
        x0, x1 = max(sx0, lx0), min(sx1, lx1)
        overlap_area = max(0, y1 - y0) * max(0, x1 - x0)
        if overlap_area / areas[small] < min_pixel_coverage:
            continue
        overlap = np.s_[y0:y1, x0:x1]
        shared_pixels = np.count_nonzero(masks[small][overlap] & masks[large][overlap])
        if shared_pixels / areas[small] < min_pixel_coverage:
            continue
        shared_voxels = len(small_voxels & observations[large].voxel_keys)
        if shared_voxels / len(small_voxels) >= min_voxel_coverage:
            suppressed.add(small)

    kept = [index for index in range(len(sources)) if index not in suppressed]
    return [observations[index] for index in kept], [sources[index] for index in kept]
