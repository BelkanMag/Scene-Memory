"""Render the Week 17 comparison figures and an optional demo video."""

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.run_castle_merge import CHECKS, LABELS
from scripts.run_temporal_regression import run_regression
from scripts.replay import ROOT, load_annotations, replay_frozen_config, add_inputs, read_config, depth_options
from scene_memory.data.frame_io import read_rgbd_frame
from scene_memory.geometry.transforms import invert_transform, transform_points
from scene_memory.memory.mask_deduplication import suppress_nested_masks
from scene_memory.memory.static_merge import merge_static_records


MODE_LABELS = {"off": "Merge off", "aggressive": "Aggressive mask dedup",
               "single": "Single-pass pairs", "multi": "Multi-merge"}
INK, MUTED, PAPER = "#182235", "#46576f", "#edf2f8"



def font(size, bold=False):
    choices = (
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in choices:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def page(size, title, subtitle):
    image = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((32, 22), title, font=font(34, bold=True), fill=INK)
    draw.text((34, 69), subtitle, font=font(19), fill=MUTED)
    return image, draw


def world_projection(frame, records, voxel_size):
    """Color the visible voxel projections by record ID on the original RGB view."""
    transform = invert_transform(frame.T_wc)
    points, colors = [], []
    for record in records:
        voxels = np.asarray(sorted(record.voxel_keys), dtype=float).reshape(-1, 3)
        camera_points = transform_points((voxels + 0.5) * voxel_size, transform)
        points.append(camera_points)
        hue = (0.08 + record.object_id * 0.61803398875) % 1
        rgb = np.array(colorsys.hsv_to_rgb(hue, 0.72, 1.0)) * 255
        colors.append(np.broadcast_to(rgb, camera_points.shape))

    if not points:
        return Image.fromarray(frame.rgb)
    points = np.concatenate(points)
    colors = np.concatenate(colors)
    positive = points[:, 2] > 0.08
    points, colors = points[positive], colors[positive]
    xy = np.rint((points @ frame.K.T)[:, :2] / points[:, 2:3]).astype(int)
    height, width = frame.depth.shape
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    xy, z, colors = xy[valid], points[valid, 2], colors[valid]
    depth = frame.depth[xy[:, 1], xy[:, 0]]
    visible = np.isfinite(depth) & (depth > 0) & (z <= depth + 2 * voxel_size)
    xy, z, colors = xy[visible], z[visible], colors[visible]
    base = Image.fromarray(frame.rgb).convert("RGBA")
    layer = Image.new("RGBA", base.size)
    draw = ImageDraw.Draw(layer)
    for i in np.argsort(z)[::-1]:
        x, y = xy[i]
        radius = int(np.clip(voxel_size * frame.K[0, 0] / (2 * z[i]), 1, 9))
        color = tuple(int(v) for v in colors[i]) + (157,)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return Image.alpha_composite(base, layer).convert("RGB")


def comparison_image(scene, views, results, modes, title, frame_id):
    image, draw = page(
        (32 + 400 * len(modes), 591), f"{scene}  /  {title}",
        f"Frame {frame_id} • same RGB-D viewpoint • voxel colors identify records",
    )
    for column, mode in enumerate(modes):
        x = 24 + 400 * column
        draw.text((x, 111), MODE_LABELS[mode], font=font(22, True), fill=INK)
        image.paste(views[mode].resize((384, 384), Image.Resampling.LANCZOS), (x, 139))
        draw.text((x + 2, 532), f"{results[mode]['record_count']} records",
                  font=font(20, True), fill=INK)
        draw.text((x + 2, 560), "Target IDs: " + results[mode]["target_pair_label"],
                  font=font(17), fill=MUTED)
    return image


def evaluate_scene(sequence, start, end, config, annotations, checks, frame_id, snapshots):
    def capture(index, observed, absent, records):
        # Copy the voxel keys now, before the next observation updates the records.
        snapshots.append([(r.object_id, sorted(r.voxel_keys)) for r in records])

    before, baseline_associations, voxel_size = replay_frozen_config(
        sequence, start, end, config, temporal_trace=capture if snapshots is not None else None
    )
    aggressive, aggressive_associations, _ = replay_frozen_config(
        sequence, start, end, config, mask_filter=suppress_nested_masks
    )
    frame = read_rgbd_frame(sequence, frame_id)
    threshold = config["static_merge"]
    results, views = {}, {}
    for mode in MODE_LABELS:
        after, associations, aliases = before, baseline_associations, {}
        if mode == "aggressive":
            after, associations = aggressive, aggressive_associations
        elif mode in ("single", "multi"):
            after, aliases, _ = merge_static_records(
                before,
                min_voxel_iou=threshold["min_voxel_iou"],
                min_cosine_similarity=threshold["min_cosine_similarity"],
                merge_only_once=(mode == "single"),
            )
        by_id = {record.object_id: record for record in after}
        groups = {instance: set() for instance in sorted(set(annotations.values()))}
        for (frame_key, candidate_id), instance in annotations.items():
            original_id = associations[frame_key].get(candidate_id)
            if original_id is not None:
                groups[instance].add(aliases.get(original_id, original_id))
        pairs = {}
        for name, check_frame, candidate_ids in checks:
            original_ids = [associations[check_frame].get(cid) for cid in candidate_ids]
            ids = [aliases.get(object_id, object_id) for object_id in original_ids]
            pairs[name] = {"final_ids": ids, "shared_voxels": None if None in ids else
                           len(by_id[ids[0]].voxel_keys & by_id[ids[1]].voxel_keys)}
        target_ids = next(iter(pairs.values()))["final_ids"]
        results[mode] = {
            "observation_count": sum(len(row) for row in associations.values()),
            "aabb_extent_xyz_m": {
                str(oid): (by_id[oid].bbox_max - by_id[oid].bbox_min).round(6).tolist()
                for oid in sorted(set().union(*groups.values()))
            },
            "record_count": len(after),
            "labeled_instance_ids": {name: sorted(ids) for name, ids in groups.items()},
            "pairs": pairs,
            "target_pair_label": " / ".join("filtered" if value is None else str(value) for value in target_ids),
        }
        views[mode] = world_projection(frame, after, voxel_size)
    return results, views, baseline_associations


def timeline_image(scene, rows, columns):
    row_height = 51
    image, draw = page(
        (1200, 150 + row_height * len(rows)), f"{scene}  /  Observation timeline",
        "Before static merging • cached frames in acquisition order",
    )
    offsets = np.cumsum((32, *(width for _, width in columns[:-1])))
    for x, (header, _) in zip(offsets, columns):
        draw.text((int(x), 110), header, font=font(18, True), fill=INK)
    for i, row in enumerate(rows):
        y = 141 + i * row_height
        draw.rounded_rectangle((25, y, 1175, y + 44), radius=6, fill="#ffffff" if i % 2 else "#dfe8f4")
        for x, value in zip(offsets, row):
            color = {"PRESENT": "#126649", "NOT_OBSERVED": "#8b581c", "MISSING": "#982d48"}.get(value, INK)
            draw.text((int(x), y + 10), value, font=font(19), fill=color)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/demo")
    add_inputs(parser)
    parser.add_argument("--ffmpeg", help="FFmpeg executable for the optional MP4 export.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = read_config(args)
    holdout = config["holdout"]
    castle = ROOT / config["week16_baseline"]["input"]
    apartment = ROOT / holdout["input"]
    castle_checks = [(item["name"], item["frame_id"], item["candidate_ids"]) for item in CHECKS]
    castle_annotations = LABELS
    apart_annotations = load_annotations(apartment / holdout["candidates_file"], 1, 7)
    apart_checks = [(row["name"], row["frame_id"], row["candidate_ids"]) for row in holdout["checks"]]
    scenes = (
        ("castle", "Castle", castle, 4, 7, castle_annotations, castle_checks, 4),
        ("apartment", "Apartment", apartment, 1, 7, apart_annotations, apart_checks, 4),
    )
    report, maps, snapshots = {"depth_filter": depth_options(config)}, {}, []
    for key, title, sequence, start, end, annotations, checks, frame_id in scenes:
        results, views, associations = evaluate_scene(
            sequence, start, end, config, annotations, checks, frame_id,
            snapshots if key == "apartment" else None,
        )
        maps[key] = views
        report[key] = {"frame_range": [start, end], "modes": results}
        for figure_key, modes, figure_title in (
            ("aggressive", ("off", "aggressive"), "Aggressive mask dedup"),
            ("static-merge", ("off", "single", "multi"), "Static 3D merge"),
        ):
            figure = comparison_image(title, views, results, modes, figure_title, frame_id)
            figure.save(args.output_dir / f"{key}-{figure_key}.png")
        if key == "apartment":
            apartment_rows = []
            for current in range(start, end + 1):
                columns = []
                for name in ("skillet", "left_box", "right_box"):
                    ids = sorted({associations[current][cid] for (f, cid), instance in annotations.items()
                                  if f == current and instance == name and cid in associations[current]})
                    columns.append(", ".join(map(str, ids)) if ids else "—")
                apartment_rows.append((str(current), "Observed" if all(value != "—" for value in columns) else "Partial", *columns))
            apart_timeline = timeline_image("Apartment", apartment_rows, (
                ("Frame", 85), ("Three labeled targets", 275), ("Skillet IDs", 330),
                ("Left box IDs", 160), ("Right box IDs", 0),
            ))
            apart_timeline.save(args.output_dir / "apartment-timeline.png")
            report[key]["timeline"] = apartment_rows
        print(title, {mode: item["record_count"] for mode, item in results.items()}, flush=True)

    dynamic = run_regression(config)
    castle_rows = []
    for row in dynamic["timeline"]:
        record = row["record_at_a"] or {}
        castle_rows.append((str(row["frame_id"]), row["event"].replace("_", " "),
                            record.get("state", "—"),
                            ("Yes" if record["observed"] else "No") if record else "—",
                            ("Yes" if record["verified_absent"] else "No") if record else "—",
                            str(record.get("missing_count", "—")),
                            str(row["target_object_id"]) if row["target_object_id"] is not None else "—"))
    report["castle"]["timeline"] = castle_rows

    report["castle"]["checks"] = dynamic["checks"]
    report["castle"]["final_frame_matches"] = dynamic["timeline"][-1]["eligible_matches"]
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not dynamic["passed"]:
        raise RuntimeError("Regression failed. Inspect comparison.json before rendering the demo.")
    from scripts.demo_video import render
    render(args.output_dir, args.ffmpeg, castle, apartment, report, dynamic, maps, snapshots)


if __name__ == "__main__":
    main()
