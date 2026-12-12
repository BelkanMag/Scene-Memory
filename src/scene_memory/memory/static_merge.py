"""Merge duplicate records in a completed static map."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from scene_memory.memory.object_association import feature_cosine
from scene_memory.memory.object_memory import ObjectRecord, State


def merge_static_records(
    records: list[ObjectRecord],
    *,
    min_voxel_iou: float,
    min_cosine_similarity: float,
    merge_only_once=False,
) -> tuple[list[ObjectRecord], dict[int, int], list[dict]]:
    """Return the final records, replaced ID mappings, and pair decisions.

    Score the original records once and merge the highest-IoU disjoint pairs.
    The input records and their frame history stay available for comparison.
    """
    if not 0 < min_voxel_iou <= 1:
        raise ValueError("min_voxel_iou must be in (0, 1]")
    if not -1 <= min_cosine_similarity <= 1:
        raise ValueError("min_cosine_similarity must be in [-1, 1]")

    remaining = {record.object_id: record for record in records}

    decisions = []
    eligible = []
    for left_id, right_id in combinations(sorted(remaining), 2):
        left, right = remaining[left_id], remaining[right_id]
        left_size, right_size = len(left.voxel_keys), len(right.voxel_keys)
        shared = len(left.voxel_keys & right.voxel_keys)
        union = left_size + right_size - shared
        iou = shared / union if union else 0.0
        cosine = feature_cosine(left.feature, right.feature)
        entry = {
            "object_ids": [left_id, right_id],
            "voxel_iou": iou,
            "cosine": cosine,
            "centroid_distance_m": float(np.linalg.norm(left.centroid - right.centroid)),
            "coverage_by_object": [
                shared / left_size if left_size else 0.0,
                shared / right_size if right_size else 0.0,
            ],
            "decision": "rejected",
        }
        decisions.append(entry)
        if State.MISSING in (left.state, right.state):
            entry["reason"] = "missing_record"
        elif iou < min_voxel_iou:
            entry["reason"] = "voxel_iou_below_threshold"
        elif cosine is None:
            entry["reason"] = "feature_unavailable"
        elif cosine < min_cosine_similarity:
            entry["reason"] = "cosine_below_threshold"
        else:
            eligible.append(entry)

    replaced_ids = {}
    used_ids = set()
    eligible.sort(key=lambda entry: (-entry["voxel_iou"], -entry["cosine"]))
    for entry in eligible:
        left_id, right_id = entry["object_ids"]
        if left_id in used_ids or right_id in used_ids:
            entry["reason"] = "record_already_merged"
            continue

        left_root = _resolve_id(left_id, replaced_ids)
        right_root = _resolve_id(right_id, replaced_ids)

        if left_root == right_root:
            entry["reason"] = "same_merged_record"
            continue

        kept, absorbed = sorted(
            (remaining[left_root], remaining[right_root]),
            key=lambda record: (record.first_seen, record.object_id),
        )       # keep object that created earlier and has smaller id.
        remaining[kept.object_id] = _combine_records(kept, absorbed)
        del remaining[absorbed.object_id]

        if merge_only_once:
            used_ids.update((left_id, right_id))

        replaced_ids[absorbed.object_id] = kept.object_id

        entry.update(
            decision="merged",
            reason="passed_thresholds",
            kept_id=kept.object_id,
            absorbed_id=absorbed.object_id,
        )

    final_replaced_ids = {
                old_id: _resolve_id(old_id, replaced_ids)
                for old_id in replaced_ids
            }

    return list(remaining.values()), final_replaced_ids, decisions


def _combine_records(kept: ObjectRecord, absorbed: ObjectRecord) -> ObjectRecord:
    observation_count = kept.observation_count + absorbed.observation_count
    feature_count = kept.feature_count + absorbed.feature_count
    if kept.feature is None:
        feature = absorbed.feature
    elif absorbed.feature is None or feature_count == 0:
        feature = kept.feature
    else:
        feature = (
            kept.feature_count * kept.feature + absorbed.feature_count * absorbed.feature
        ) / feature_count

    latest = max(
        (kept, absorbed),
        key=lambda record: (record.last_seen, record.state == State.PRESENT, record.confidence),
    )
    return replace(
        kept,
        centroid=(
            kept.observation_count * kept.centroid + absorbed.observation_count * absorbed.centroid
        ) / observation_count,
        bbox_min=np.minimum(kept.bbox_min, absorbed.bbox_min),
        bbox_max=np.maximum(kept.bbox_max, absorbed.bbox_max),
        voxel_keys=kept.voxel_keys | absorbed.voxel_keys,
        observation_count=observation_count,
        last_seen=latest.last_seen,
        confidence=latest.confidence,
        state=latest.state,
        missing_count=latest.missing_count,
        feature_count=feature_count,
        feature=feature,
        semantic_label=kept.semantic_label or absorbed.semantic_label,
        last_points_world=latest.last_points_world,
    )


def _resolve_id(object_id, replaced_ids):
    while object_id in replaced_ids:
        object_id = replaced_ids[object_id]
    return object_id
