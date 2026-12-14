"""Compare the three static merge modes on the annotated Week 17 holdout."""

import argparse
import json
from pathlib import Path

from scripts.replay import ROOT, depth_options, add_inputs, read_config, replay_frozen_config
from scripts.replay import MODES, evaluate_mode, load_annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/demo/holdout_comparison")
    args = parser.parse_args()

    try:
        config = read_config(args)
        holdout = config["holdout"]
        sequence = ROOT / holdout["input"]
        annotation_path = sequence / holdout["candidates_file"]
        start, end = holdout["start_frame"], holdout["end_frame"]
        annotations = load_annotations(annotation_path, start, end)
        for check in holdout["checks"]:
            instances = [annotations[check["frame_id"], candidate_id] for candidate_id in check["candidate_ids"]]
            if (instances[0] == instances[1]) != check["expect_same_instance"]:
                raise ValueError(f"Check {check['name']} disagrees with the annotations.")

        association = config["association"]
        thresholds = config["static_merge"]
        absence = config["absence"]
        before, associations, voxel_size = replay_frozen_config(sequence, start, end, config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    run_settings = {
        "input": str(sequence),
        "annotations": str(annotation_path),
        "frame_range": [start, end],
        "voxel_size_m": voxel_size,
        "depth_filter": depth_options(config),
        "association": association,
        "absence": absence,
        "static_merge": thresholds,
        "mask_deduplication": False,
    }
    summary = {"settings": run_settings, "modes": {}}
    for mode in MODES:
        result = evaluate_mode(before, associations, annotations, holdout["checks"], thresholds, mode)
        log_path = args.output_dir / f"merge-{mode}" / "merge_log.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = {
            **run_settings,
            **result,
            "candidate_to_object_by_frame": associations,
        }
        log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        summary["modes"][mode] = {
            key: result[key] for key in (
                "record_count_after", "instance_final_ids", "box_overlap", "checks"
            )
        }
        print(f"{mode}: {len(before)} -> {result['record_count_after']} records")
        for name, check in result["checks"].items():
            print(f"  {name}: {check['before_ids']} -> {check['final_ids']} ({check['status']})")

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Comparison saved to {summary_path}")


if __name__ == "__main__":
    main()
