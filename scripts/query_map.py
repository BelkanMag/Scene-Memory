"""Rank objects in a replayed 3D map with CLIP and optionally inspect them in Open3D."""

import argparse
import colorsys
from pathlib import Path

import numpy as np

from scene_memory.data.frame_io import read_rgbd_frame
from scene_memory.geometry.transforms import invert_transform
from scene_memory.mapping.voxel_map import VoxelMap
from scene_memory.memory.mask_deduplication import suppress_nested_masks
from scene_memory.memory.object_memory import State
from scene_memory.memory.object_retrieval import rank_objects
from scene_memory.memory.static_merge import merge_static_records
from scripts.replay import MODES, add_inputs, read_config, replay_frozen_config
from scripts.visualization import rgbd_frame_to_open3d

SCENES = {"castle": "week16_baseline", "apartment": "holdout"}
COLORS = [(0.2, 1.0, 0.4), (1.0, 0.92, 0.12), (1.0, 0.45, 0.08)]


def load_map(config, scene, merge, *, mask_aggressive=False):
    settings = config[SCENES[scene]]
    sequence = Path(settings["input"])
    start, end = settings["start_frame"], settings["end_frame"]
    records, _, size = replay_frozen_config(
        sequence, start, end, config,
        mask_filter=suppress_nested_masks if mask_aggressive else None,
    )
    if merge != "off":
        thresholds = config["static_merge"]
        records, _, _ = merge_static_records(
            records, min_voxel_iou=thresholds["min_voxel_iou"],
            min_cosine_similarity=thresholds["min_cosine_similarity"],
            merge_only_once=merge == "single",
        )
    return records, size, sequence, range(start, end + 1)


def hit_geometry(record, grid, color):
    import open3d as o3d

    # The retrieval tuple only carries the latest surface. Draw the full fused record.
    xyz = grid.voxel_to_world(np.asarray(list(record.voxel_keys)))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    box = o3d.geometry.AxisAlignedBoundingBox(record.bbox_min, record.bbox_max)
    lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(box)
    return cloud.paint_uniform_color(color), lines.paint_uniform_color(color)


def show_map(title, sequence, frames, size, hits):
    import open3d as o3d
    from open3d.visualization import gui, rendering

    background = o3d.geometry.PointCloud()
    for index in frames:
        frame = read_rgbd_frame(sequence, index)
        background += rgbd_frame_to_open3d(frame)
    background = background.voxel_down_sample(size / 2)
    np.asarray(background.colors)[:] *= 0.55

    app = gui.Application.instance
    app.initialize()
    window = app.create_window(title, 1152, 900)
    view = gui.SceneWidget()
    view.scene = rendering.Open3DScene(window.renderer)
    view.scene.set_background([0.035, 0.055, 0.08, 1.0])
    window.add_child(view)

    def layout(_context):
        view.frame = window.content_rect

    def add(name, geometry, width, shader="defaultUnlit"):
        material = rendering.MaterialRecord()
        material.shader = shader
        material.point_size = material.line_width = width
        view.scene.add_geometry(name, geometry, material)

    window.set_on_layout(layout)
    add("Scene", background, 2.0)
    grid = VoxelMap(size)
    anchors = []
    for i, (record, label) in enumerate(hits):
        color = COLORS[i] if i < 3 else colorsys.hsv_to_rgb((i * 0.618) % 1, 0.8, 1)
        cloud, lines = hit_geometry(record, grid, color)
        add(f"Voxels {i}", cloud, 7.0)
        add(f"Box {i}", lines, 3.0, "unlitLine")
        anchor = (record.bbox_min + record.bbox_max) / 2
        anchor[1] = record.bbox_max[1] + size
        # Separate labels for overlapping fragments in the initial camera view.
        rotation = frame.T_wc[:3, :3]
        x, y, z = rotation.T @ (anchor - frame.T_wc[:3, 3])
        if z > 0:
            u, v = x / z, y / z
            while any(abs(u - a) < 0.45 and abs(v - b) < 0.08 for a, b in anchors):
                v -= 0.09
            anchors.append((u, v))
            anchor += rotation[:, 1] * (v * z - y)
        tag = view.add_3d_label(anchor, label)
        tag.color = gui.Color(*color)
        tag.scale = 1.2

    height, width = frame.depth.shape
    view.setup_camera(frame.K, invert_transform(frame.T_wc), width, height, view.scene.bounding_box)
    app.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--scene", choices=SCENES, default="castle")
    parser.add_argument("--merge", choices=MODES, default="multi")
    parser.add_argument("--mask-aggressive", action="store_true",
                        help="Suppress nested masks before association, independently of --merge")
    parser.add_argument("--query", required=True, type=str.strip)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--state", nargs="+", choices=[s.name for s in State], default=["PRESENT"])
    parser.add_argument("--vis", action="store_true", help="Show the ranked records in Open3D")
    args = parser.parse_args()
    if not args.query or args.top_k < 1:
        parser.error("Provide a nonempty query and a positive --top-k.")

    import torch
    from scene_memory.perception.region_encoder import RegionEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = read_config(args)
    records, size, sequence, frames = load_map(
        config, args.scene, args.merge, mask_aggressive=args.mask_aggressive
    )
    masks = "aggressive" if args.mask_aggressive else "off"
    title = f"{args.scene} / masks {masks} / merge {args.merge} / {args.query}"
    print(f"{title} | {len(records)} records | CLIP on {device}", flush=True)
    print(f"depth_gap_m={config['depth_gap_m']}  max_depth_m={config['max_depth_m']}  "
          f"min_depth_layer_fraction={config['min_depth_layer_fraction']}")
    text = RegionEncoder(device=device).encode_texts([args.query])[0]
    ranked = rank_objects(records, text, top_k=args.top_k, allowed_states=args.state)
    by_id = {r.object_id: r for r in records}
    hits = []
    for rank, (oid, score, _, state, last) in enumerate(ranked, 1):
        label = f"#{rank} ID {oid} ({score:.3f})"
        print(f"{label}  {state.name}  last seen F{last}")
        hits.append((by_id[oid], label))
    if not hits:
        print("No records with CLIP features match the selected states.")
    elif args.vis:
        show_map(title, sequence, frames, size, hits)


if __name__ == "__main__":
    main()
