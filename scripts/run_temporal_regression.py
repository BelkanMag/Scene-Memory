"""Replay the Week 14 occlusion and move sequence with frozen Week 17 settings."""

import argparse
import json
from pathlib import Path

from scripts.replay import ROOT, depth_options, add_inputs, read_config, replay_frozen_config


def check_timeline(timeline, absence):
    first = next(row for row in timeline if row["event"] == "target_at_a")
    occluded = next(row for row in timeline if row["event"] == "target_occluded_at_a")
    reobserved = next(row for row in timeline if row["event"] == "target_visible_at_a")
    moved = [row for row in timeline if row["event"] == "target_at_b"]
    first_a = first["record_at_a"] or {}
    occluded_a = occluded["record_at_a"] or {}
    reobserved_a = reobserved["record_at_a"] or {}
    old_id = first_a.get("object_id")

    # The state must follow the observed evidence, even before MISSING is reached.
    count_threshold = absence["missing_count_threshold"]
    confidence_threshold = absence["missing_confidence_threshold"]
    previous = reobserved_a
    valid_updates = bool(moved)
    for row in moved:
        current = row["record_at_a"]
        if not current or not previous:
            valid_updates = False
        else:
            missing = (
                current["missing_count"] >= count_threshold
                and current["confidence"] <= confidence_threshold
            )
            valid_updates &= (
                not current["observed"]
                and current["last_seen"] == previous["last_seen"]
                and current["missing_count"] == previous["missing_count"] + int(current["verified_absent"])
                and current["state"] == ("MISSING" if missing else "NOT_OBSERVED")
            )
        previous = current

    return {
        "a_initialized": first_a.get("observed") is True and first_a["state"] == "PRESENT",
        "occlusion_preserves_a": (
            occluded_a.get("observed") is False
            and not occluded_a["verified_absent"]
            and occluded_a["state"] == "NOT_OBSERVED"
            and occluded_a["missing_count"] == first_a.get("missing_count")
            and occluded_a["last_seen"] == first_a.get("last_seen")
            and occluded_a["confidence"] == first_a.get("confidence")
        ),
        "a_reobserved_with_same_id": (
            old_id is not None
            and reobserved["target_object_id"] == old_id
            and reobserved_a.get("observed") is True
            and reobserved_a["state"] == "PRESENT"
            and reobserved_a["missing_count"] == 0
            and reobserved_a["last_seen"] == reobserved["frame_id"]
        ),
        "a_updates_follow_absence_evidence": valid_updates,
        "a_becomes_missing": bool(previous) and bool(moved) and previous["state"] == "MISSING",
        "b_observed_with_id_distinct_from_a": bool(moved) and old_id is not None and all(
            row["target_object_id"] not in (None, old_id)
            and row["target_record"].get("observed") is True
            and row["target_record"]["state"] == "PRESENT"
            for row in moved
        ),
    }


def run_regression(config):
    settings = config["temporal_regression"]
    sequence = ROOT / settings["input"]
    candidates = {int(frame_id): candidate_id for frame_id, candidate_id in settings["target_candidates"].items()}
    events = json.loads((sequence / "events.json").read_text(encoding="utf-8"))
    snapshots = {}
    eligible = {}

    def capture_matches(frame_id, sources, event, index, object_id, **metrics):
        if event != "eligible" or sources[index]["candidate_id"] != candidates.get(frame_id):
            return
        eligible.setdefault(frame_id, []).append({
            "object_id": object_id,
            "centroid_distance_m": metrics["distance_m"],
            "voxel_coverage": metrics["coverage"],
            "cosine": metrics["cosine"],
            "score": -metrics["priority"],
        })

    def capture_temporal_state(frame_id, observed_ids, verified_absent_ids, records):
        snapshots[frame_id] = {
            record.object_id: {
                "object_id": record.object_id,
                "observed": record.object_id in observed_ids,
                "verified_absent": record.object_id in verified_absent_ids,
                "missing_count": record.missing_count,
                "state": record.state.name,
                "confidence": record.confidence,
                "last_seen": record.last_seen,
            }
            for record in records
        }

    start, end = events[0]["frame_id"], events[-1]["frame_id"]
    _, associations, voxel_size = replay_frozen_config(
        sequence, start, end, config, temporal_trace=capture_temporal_state,
        association_trace=capture_matches,
    )
    first_a_frame = next(event["frame_id"] for event in events if event["event"] == "target_at_a")
    old_id = associations[first_a_frame].get(candidates[first_a_frame])
    timeline = []
    for event in events:
        frame_id = event["frame_id"]
        candidate_id = candidates.get(frame_id)
        target_id = associations[frame_id].get(candidate_id)
        frame_records = snapshots[frame_id]
        timeline.append({
            **event,
            "target_candidate_id": candidate_id,
            "target_object_id": target_id,
            "eligible_matches": eligible.get(frame_id, []),
            "target_record": frame_records.get(target_id, {}),
            "record_at_a": frame_records.get(old_id),
        })

    checks = check_timeline(timeline, config["absence"])
    b_ids = sorted({
        row["target_object_id"] for row in timeline
        if row["event"] == "target_at_b" and row["target_object_id"] is not None
    })
    return {
        "input": str(sequence),
        "frame_range": [start, end],
        "voxel_size_m": voxel_size,
        "depth_filter": depth_options(config),
        "association": config["association"],
        "absence": config["absence"],
        "static_merge": False,
        "mask_deduplication": False,
        "record_id_at_a": old_id,
        "observed_record_ids_at_b": b_ids,
        "checks": checks,
        "passed": all(checks.values()),
        "timeline": timeline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/demo/temporal_regression")
    args = parser.parse_args()

    try:
        config = read_config(args)
        result = run_regression(config)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.error(f"Cannot replay the temporal scenario: {error}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "temporal_regression.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, passed in result["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    print(f"A record: {result['record_id_at_a']}; B records: {result['observed_record_ids_at_b']}")
    print(f"Log: {output}")
    print(f"{sum(result['checks'].values())}/{len(result['checks'])} regression checks passed")
    if not result["passed"]:
        parser.exit(1, "Temporal regression failed. See the frame-by-frame log.\n")


if __name__ == "__main__":
    main()
