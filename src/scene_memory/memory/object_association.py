import numpy as np

from scene_memory.memory.object_memory import ObjectMemory, ObjectObservation, ObjectRecord
from scene_memory.memory.object_visibility import visible_voxel_keys


def feature_cosine(observation_feature, record_feature):
    if observation_feature is None or record_feature is None:
        return None
    norm = np.linalg.norm(observation_feature) * np.linalg.norm(record_feature)
    if not np.isfinite(norm) or norm == 0:
        return None
    return float(np.clip(np.dot(observation_feature, record_feature) / norm, -1.0, 1.0))


def match_observations(
    observations: list[ObjectObservation],
    records: list[ObjectRecord],
    *,
    config: tuple,
    mode: str = "geo",
    visible_voxels_by_id=None,
    trace = None,
) -> dict[int, int]:
    """Return one-to-one matches from observation index to memory object ID.

    Both modes use distance or observation-side voxel coverage to admit pairs.
    The feature mode adds a minimum cosine and uses appearance in the ranking.

    Params:
        config: for geo mode, (max_centroid_distance, min_voxel_coverage).
                for feature mode, (max_centroid_distance, min_voxel_coverage, min_cosine_similarity)
        mode: "geo" or "feature".

    Returns:
        dict[index, object_id]. index is from 0 to len(observations)-1.
    """
    if mode == "geo":
        max_centroid_distance, min_voxel_coverage, min_voxel_iou = config
    elif mode == "feature":
        max_centroid_distance, min_voxel_coverage, min_voxel_iou, min_cosine_similarity = config
    else:
        raise ValueError(f"Unknown association mode: {mode!r}")

    candidates = []     # store the overall match elements needed of every object for every record. total len(observations) * len(records) elements.
    for index, observation in enumerate(observations):
        observation_voxel_count = len(observation.voxel_keys)
        for record in records:

            visible_iou = None
            if visible_voxels_by_id is not None:
                observed = observation.voxel_keys
                visible = visible_voxels_by_id[record.object_id]
                union = observed | visible
                visible_iou = len(observed & visible) / len(union) if union else 0.0

            distance = np.linalg.norm(observation.centroid - record.centroid)
            nearby = distance < max_centroid_distance
            coverage = 0.0
            if observation_voxel_count and (mode == "feature" or not nearby):
                coverage = len(observation.voxel_keys & record.voxel_keys) / observation_voxel_count

            if visible_voxels_by_id is not None:
                overlaps = observation_voxel_count > 0 and visible_iou >= min_voxel_iou
                if not overlaps:
                    if trace is not None:
                        trace("geometry_rejected", index, record.object_id, distance_m=float(distance), coverage=coverage, visible_iou=visible_iou, nearby=nearby, overlaps=overlaps)
                    continue
            else:
                overlaps = observation_voxel_count > 0 and coverage >= min_voxel_coverage
                if not (nearby or overlaps):
                    if trace is not None:
                        trace("geometry_rejected", index, record.object_id, distance_m=float(distance), coverage=coverage, visible_iou=visible_iou, nearby=nearby, overlaps=overlaps)
                    continue

            if visible_voxels_by_id is not None:
                priority = -visible_iou
            else:
                priority = distance

            cosine=None
            if mode == "feature":
                proximity = 1.0 - distance / max_centroid_distance if nearby else 0.0
                if visible_voxels_by_id is not None:
                    geometry_score = visible_iou
                else:
                    geometry_score = max(proximity, coverage)
                cosine = feature_cosine(observation.feature, record.feature)
                if cosine is None:
                    score = geometry_score
                elif cosine < min_cosine_similarity:
                    if trace is not None:
                        trace("feature_rejected", index, record.object_id, cosine=cosine)
                    continue
                else:
                    appearance_score = (cosine + 1.0) / 2.0
                    score = (geometry_score + appearance_score) / 2.0
                priority = -score

            candidates.append((priority, distance, index, record.object_id))
            if trace is not None:
                trace("eligible", index, record.object_id, cosine=cosine, priority=float(priority),
                      distance_m=float(distance), coverage=coverage)

    candidates.sort(key=lambda pair: pair[:2])
    match_dict = {}
    record_owner = {}
    for priority, distance, index, object_id in candidates:
        # if the object has already been matched to a recorded object, or the recorded object has already been matched to an object, then it can't be matched to another recorded object/observed object.
        if index in match_dict:
            if trace is not None:
                trace("observation_already_matched", index, object_id,
                    selected_object_id=match_dict[index])
            continue

        if object_id in record_owner:
            if trace is not None:
                trace("record_taken", index, object_id,
                    winner_idx=record_owner[object_id])
            continue

        match_dict[index] = object_id
        record_owner[object_id] = index
        if trace is not None:
            trace("matched", index, object_id, priority=float(priority))

    return match_dict

def integrate_observations(
    memory: ObjectMemory,
    observations: list[ObjectObservation],
    *,
    max_centroid_distance,
    min_voxel_coverage,
    min_voxel_iou=0.25,
    min_cosine_similarity=0.65,
    mode="geo",
    visible_voxels_by_id=None,
    trace=None,
) -> list[int]:
    """Update memory and return object IDs in the input observation order."""
    config = (max_centroid_distance, min_voxel_coverage, min_voxel_iou)
    if mode == "feature":
        config += (min_cosine_similarity,)
    match_dict = match_observations(observations, memory.get_all_objects(), config=config, mode=mode, visible_voxels_by_id=visible_voxels_by_id, trace=trace)

    object_ids = []
    for index, observation in enumerate(observations):
        if index in match_dict:
            object_id = match_dict[index]
            memory.update_object(object_id, observation)
            event = "updated"
        else:
            object_id = memory.add_object(observation)
            event="created"

        if trace is not None:
            trace(event, index, object_id)

        object_ids.append(object_id)

    return object_ids
