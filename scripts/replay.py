"""Shared cached RGB-D replay and pair evaluation for the two preview sequences."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

from scene_memory.data.frame_io import read_rgbd_frame
from scripts.preview_cache import cache_path, load_cached_observations
from scene_memory.geometry.camera import pinhole_intrinsics
from scene_memory.mapping.voxel_map import VoxelMap
from scene_memory.memory.object_memory import ObjectMemory
from scene_memory.memory.object_memory_pipeline import ObjectMemoryPipeline
from scene_memory.memory.static_merge import merge_static_records


ROOT = Path(__file__).resolve().parents[1]
MODES = ("off", "single", "multi")


def _depth_limit(value):
    if value.lower() == "none":
        return None
    metres = float(value)
    if not math.isfinite(metres) or metres <= 0:
        raise argparse.ArgumentTypeError("Use a positive distance in metres or 'none'.")
    return metres


def _fraction(value):
    fraction = float(value)
    if not 0 < fraction <= 1:
        raise argparse.ArgumentTypeError("Use a fraction in (0, 1].")
    return fraction


def add_depth_inputs(parser):
    parser.add_argument("--config", type=Path, default=ROOT / "configs/week17.json")
    parser.add_argument("--depth-gap", dest="depth_gap_m", type=_depth_limit, default=argparse.SUPPRESS,
                        help="Split sorted mask depths at gaps above this many metres, or 'none'.")
    parser.add_argument("--max-depth", dest="max_depth_m", type=_depth_limit, default=argparse.SUPPRESS,
                        help="Discard depths beyond this many metres, or 'none' for no cap.")
    parser.add_argument("--min-depth-layer-fraction", type=_fraction, default=argparse.SUPPRESS,
                        help="Minimum share of valid pixels in the largest depth layer.")


def add_inputs(parser):
    add_depth_inputs(parser)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Parent of dynamic_preview and holdout_preview")


def depth_options(config):
    return {
        "depth_gap": config["depth_gap_m"],
        "max_depth": config["max_depth_m"],
        "min_depth_layer_fraction": config["min_depth_layer_fraction"],
    }


def read_config(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for name in ("depth_gap_m", "max_depth_m", "min_depth_layer_fraction"):
        if hasattr(args, name):
            config[name] = getattr(args, name)
    if not 0 < config["min_depth_layer_fraction"] <= 1:
        raise ValueError("min_depth_layer_fraction must be in (0, 1].")
    if not hasattr(args, "data_dir"):
        return config
    for key in ("week16_baseline", "temporal_regression", "holdout"):
        name = Path(config[key]["input"]).name
        config[key]["input"] = str(args.data_dir.resolve() / name)
    return config


def replay(
    sequence_dir, start_frame, end_frame, *, voxel_size_m=None,
    use_visible_iou=False, frame_options=None, temporal_options=None,
    mask_filter=None, depth_filter=None, association_trace=None,
):
    metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
    if not 0 <= start_frame <= end_frame < metadata["frame_count"]:
        raise ValueError("frame range must fall within the cached sequence")
    intrinsics = pinhole_intrinsics(metadata["height"], metadata["width"], metadata["hfov"])
    grid = VoxelMap() if voxel_size_m is None else VoxelMap(voxel_size=voxel_size_m)
    memory = ObjectMemory()
    pipeline = ObjectMemoryPipeline(memory, **(temporal_options or {}))
    associations = {}
    options = {"mode": "feature", **(frame_options or {})}
    if use_visible_iou:
        options["voxel_map"] = grid

    for frame_id in range(start_frame, end_frame + 1):
        frame = read_rgbd_frame(sequence_dir, frame_id, intrinsics)
        observations, sources = load_cached_observations(
            frame, cache_path(sequence_dir, frame_id), grid,
            include_masks=mask_filter is not None, **(depth_filter or {}),
        )
        if mask_filter is not None:
            observations, sources = mask_filter(observations, sources)
        if association_trace is not None:
            options["trace"] = partial(association_trace, frame_id, sources)
        object_ids = pipeline.process_rgbd_frame(frame, observations, **options)
        associations[frame_id] = {
            source["candidate_id"]: object_id for source, object_id in zip(sources, object_ids)
        }

    return memory.get_all_objects(), associations, grid.voxel_size


def replay_frozen_config(
    sequence, start, end, config, *, temporal_trace=None, mask_filter=None, association_trace=None,
):
    """Run the same configured per-frame association for both Week 17 evaluations."""
    association = config["association"]
    if association["mode"] != "feature":
        raise ValueError("The Week 17 replay uses feature association.")
    absence = config["absence"]
    return replay(
        sequence,
        start,
        end,
        voxel_size_m=config["voxel_size_m"],
        use_visible_iou=association["use_visible_iou"],
        frame_options={
            "max_centroid_distance": association["max_centroid_distance_m"],
            "min_voxel_coverage": association["min_voxel_coverage"],
            "min_cosine_similarity": association["min_cosine_similarity"],
            "depth_margin_m": absence["depth_margin_m"],
            "min_valid_pixels": absence["min_valid_pixels"],
            "min_free_fraction": absence["min_free_fraction"],
            "temporal_trace": temporal_trace,
        },
        temporal_options={
            "missing_count_threshold": absence["missing_count_threshold"],
            "missing_confidence_threshold": absence["missing_confidence_threshold"],
        },
        mask_filter=mask_filter,
        depth_filter=depth_options(config),
        association_trace=association_trace,
    )


def load_annotations(path, start_frame, end_frame):
    annotations = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        frame_id = row["frame_id"]
        if not start_frame <= frame_id <= end_frame:
            raise ValueError(f"Annotated frame {frame_id} is outside the replay range.")
        for instance, candidate_ids in row.items():
            if instance == "frame_id":
                continue
            for candidate_id in candidate_ids:
                key = (frame_id, candidate_id)
                if key in annotations:
                    raise ValueError(f"Duplicate annotation for frame {frame_id}, C{candidate_id}.")
                annotations[key] = instance
    return annotations


def evaluate_mode(before, associations, annotations, checks, thresholds, mode):
    after, replaced_ids, decisions = before, {}, []
    if mode != "off":
        after, replaced_ids, decisions = merge_static_records(
            before,
            min_voxel_iou=thresholds["min_voxel_iou"],
            min_cosine_similarity=thresholds["min_cosine_similarity"],
            merge_only_once=mode == "single",
        )

    by_id = {record.object_id: record for record in after}
    by_pair = {tuple(decision["object_ids"]): decision for decision in decisions}
    labeled_observations = {}
    for (frame_id, candidate_id), instance in annotations.items():
        before_id = associations[frame_id].get(candidate_id)
        final_id = replaced_ids.get(before_id, before_id)
        labeled_observations[frame_id, candidate_id] = {
            "frame_id": frame_id,
            "candidate_id": candidate_id,
            "instance": instance,
            "before_id": before_id,
            "final_id": final_id,
        }
    instance_ids = {name: set() for name in sorted(set(annotations.values()))}
    for observation in labeled_observations.values():
        if observation["final_id"] is not None:
            instance_ids[observation["instance"]].add(observation["final_id"])

    left = instance_ids.get("left_box", set())
    right = instance_ids.get("right_box", set())
    left_voxels = set().union(*(by_id[object_id].voxel_keys for object_id in left))
    right_voxels = set().union(*(by_id[object_id].voxel_keys for object_id in right))
    box_overlap = {
        "shared_final_ids": sorted(left & right),
        "final_shared_voxel_count": len(left_voxels & right_voxels) if left and right else None,
    }

    check_results = {}
    for check in checks:
        first, second = (
            labeled_observations[check["frame_id"], candidate_id]
            for candidate_id in check["candidate_ids"]
        )
        before_ids = [first["before_id"], second["before_id"]]
        final_ids = [first["final_id"], second["final_id"]]
        same_instance = check["expect_same_instance"]
        comparison = None
        shared_voxels = None
        if None in before_ids:
            status = "candidate_unmapped"
        else:
            comparison = by_pair.get(tuple(sorted(before_ids)))
            shared_voxels = len(by_id[final_ids[0]].voxel_keys & by_id[final_ids[1]].voxel_keys)
            if same_instance and before_ids[0] == before_ids[1]:
                status = "not_triggered"
            elif mode == "off" and same_instance:
                status = "baseline_distinct_ids"
            else:
                status = "passed" if (final_ids[0] == final_ids[1]) == same_instance else "failed"
        check_results[check["name"]] = {
            **check,
            "before_ids": before_ids,
            "final_ids": final_ids,
            "status": status,
            "final_shared_voxel_count": shared_voxels,
            "comparison": comparison,
        }

    return {
        "merge_mode": mode,
        "record_count_before": len(before),
        "record_count_after": len(after),
        "instance_final_ids": {name: sorted(ids) for name, ids in instance_ids.items()},
        "box_overlap": box_overlap,
        "checks": check_results,
        "replaced_ids": replaced_ids,
        "labeled_observations": list(labeled_observations.values()),
        "compared_pair_count": len(decisions),
        "overlapping_pair_decisions": [entry for entry in decisions if entry["voxel_iou"] > 0],
    }
