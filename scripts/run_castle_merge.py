"""Compare the Castle can and chair backs under three static merge settings."""

import argparse
import json
from pathlib import Path

from scripts.replay import ROOT, depth_options, MODES, add_inputs, evaluate_mode, read_config, replay_frozen_config


CHECKS = (
    dict(name="same_can", frame_id=4, candidate_ids=[54, 123], expect_same_instance=True),
    dict(name="separate_chair_backs", frame_id=4, candidate_ids=[81, 74], expect_same_instance=False),
)
LABELS = {(4, 54): "can", (4, 123): "can", (4, 81): "chair_a", (4, 74): "chair_b"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/demo/castle")
    parser.add_argument("--query", help="Optionally rank pre-merge records with CLIP on CUDA.")
    parser.add_argument("--state", nargs="+", choices=["PRESENT", "NOT_OBSERVED", "MISSING"],
                        default=["PRESENT"], help="States included in the query")
    args = parser.parse_args()
    config = read_config(args)
    settings = config["week16_baseline"]
    records, associations, _ = replay_frozen_config(
        ROOT / settings["input"], settings["start_frame"], settings["end_frame"], config
    )
    for mode in MODES:
        result = evaluate_mode(records, associations, LABELS, CHECKS, config["static_merge"], mode)
        result.pop("box_overlap")
        result["depth_filter"] = depth_options(config)
        result["candidate_to_object_by_frame"] = associations
        log = args.output_dir / f"merge-{mode}" / "merge_log.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        pairs = [check["final_ids"] for check in result["checks"].values()]
        print(f"{mode}: {result['record_count_after']} records, can {pairs[0]}, chairs {pairs[1]}")
    if args.query:
        from scene_memory.memory.object_retrieval import rank_objects
        from scene_memory.perception.region_encoder import RegionEncoder

        text = RegionEncoder().encode_texts([args.query])[0]
        for oid, score, _, state, last_seen in rank_objects(records, text, allowed_states=args.state):
            print(f"ID {oid}  cosine {score:.3f}  {state.name}  last seen F{last_seen}")


if __name__ == "__main__":
    main()
