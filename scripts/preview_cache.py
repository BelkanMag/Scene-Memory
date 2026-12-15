"""Read cached masks and region features, or recompute them on CUDA."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scene_memory.data.frame_io import read_rgbd_frame
from scene_memory.memory.object_proposals import observations_from_masks


CLIP_BATCH_SIZE = 32


def cache_path(sequence_dir, frame_id):
    return sequence_dir / "perception_cache" / f"frame_{frame_id:04d}.npz"


def build_cache(sequence_dir, frame_ids, K):
    from scene_memory.perception.region_encoder import RegionEncoder
    from scene_memory.perception.segmenter import SAMSegmenter

    segmenter = SAMSegmenter()
    encoder = RegionEncoder()
    for frame_id in frame_ids:
        frame = read_rgbd_frame(sequence_dir, frame_id, K)
        candidates = segmenter.generate(frame.rgb)
        candidate_ids = np.asarray([entry["candidate_id"] for entry in candidates], dtype=int)
        boxes = [entry["bbox_xyxy"] for entry in candidates]
        if candidates:
            masks = np.stack([entry["mask"] for entry in candidates])
            features = np.concatenate([
                encoder.encode_regions(frame.rgb, boxes[start:start + CLIP_BATCH_SIZE])
                for start in range(0, len(boxes), CLIP_BATCH_SIZE)
            ])
        else:
            masks = np.empty((0, *frame.depth.shape), dtype=bool)
            features = np.empty((0, 0), dtype=np.float32)

        path = cache_path(sequence_dir, frame_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(
                temporary,
                candidate_ids=candidate_ids,
                boxes=np.asarray(boxes, dtype=int).reshape(-1, 4),
                masks=masks,
                features=features,
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Frame {frame_id:04d}: cached {len(candidate_ids)} candidates", flush=True)


def load_cached_observations(
    frame, path, voxel_map, include_masks=False, max_depth=None, depth_gap=0.5,
    min_depth_layer_fraction=0.70,
):
    with np.load(path, allow_pickle=False) as cache:
        candidates = []
        features_by_id = {}
        for candidate_id, box, mask, feature in zip(
            cache["candidate_ids"], cache["boxes"], cache["masks"], cache["features"]
        ):
            candidate_id = int(candidate_id)
            candidates.append({"candidate_id": candidate_id, "bbox_xyxy": box.tolist(), "mask": mask})
            features_by_id[candidate_id] = feature

    observations, sources = observations_from_masks(
        frame, candidates, voxel_map, max_depth=max_depth, depth_gap=depth_gap,
        min_depth_layer_fraction=min_depth_layer_fraction,
    )
    # 3D filtering may discard candidates, so join embeddings by candidate ID.
    if include_masks:
        masks_by_id = {c["candidate_id"]: c["mask"] for c in candidates}

    for observation, source in zip(observations, sources):
        candidate_id = source["candidate_id"]
        observation.feature = features_by_id[candidate_id]
        if include_masks:
            source["mask"] = masks_by_id[candidate_id]

    return observations, sources
