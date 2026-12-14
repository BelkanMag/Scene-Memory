"""Cache per-frame SAM2/CLIP outputs and inspect 3D observations in Open3D."""

import argparse
import json
from pathlib import Path

import numpy as np

from scene_memory.data.frame_io import read_rgbd_frame
from scene_memory.geometry.camera import pinhole_intrinsics
from scene_memory.geometry.transforms import invert_transform
from scene_memory.mapping.voxel_map import VoxelMap
from scripts.preview_cache import build_cache, cache_path, load_cached_observations
from scripts.replay import add_depth_inputs, depth_options, read_config
from scripts.visualization import rgbd_frame_to_open3d, show_rgbd_frame

DEFAULT_SEQUENCE = Path(__file__).resolve().parents[1] / "data/dynamic_preview"


def show_frame(background, observations, sources, frame):
    import open3d as o3d
    from open3d.visualization import gui, rendering

    app = gui.Application.instance
    app.initialize()
    window = app.create_window(f"Frame {frame.frame_id:04d} | Candidate IDs", 1000, 800)
    view = gui.SceneWidget()
    view.scene = rendering.Open3DScene(window.renderer)
    view.scene.set_background([0.06, 0.06, 0.06, 1.0])
    window.add_child(view)

    def layout(_context):
        view.frame = window.content_rect

    window.set_on_layout(layout)

    cloud = rgbd_frame_to_open3d(background)

    background_material = rendering.MaterialRecord()
    background_material.shader = "defaultUnlit"
    background_material.point_size = 2.0
    view.scene.add_geometry("Background", cloud, background_material)

    candidate_material = rendering.MaterialRecord()
    candidate_material.shader = "defaultUnlit"
    candidate_material.point_size = 4.0
    for observation, source in zip(observations, sources):
        candidate_id = source["candidate_id"]
        candidate = o3d.geometry.PointCloud()
        candidate.points = o3d.utility.Vector3dVector(observation.points_world)
        color = np.random.default_rng(candidate_id).uniform(0.45, 1.0, size=3)
        candidate.paint_uniform_color(color)
        name = f"C{candidate_id}"
        view.scene.add_geometry(name, candidate, candidate_material)
        label = view.add_3d_label(observation.centroid, name)
        label.color = gui.Color(*color)
        label.scale = 1.25

    height, width = frame.depth.shape
    view.setup_camera(frame.K, invert_transform(frame.T_wc), width, height, view.scene.bounding_box)
    app.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_depth_inputs(parser)
    parser.add_argument("--input", type=Path, default=DEFAULT_SEQUENCE, help="RGB-D sequence directory")
    parser.add_argument("--frame", type=int, help="Visualize this frame, or cache only this frame")
    parser.add_argument("--build-cache", action="store_true", help="Run SAM2 and CLIP and save their outputs")
    parser.add_argument("--candidate-id", type=int, help="Show only this candidate from the selected frame")
    parser.add_argument(
        "--list-candidates", action="store_true", help="Print candidate IDs and boxes without opening Open3D"
    )
    parser.add_argument("--rgb-only", action="store_true", help="Show just the RGB-D point cloud")
    args = parser.parse_args()
    if sum([args.rgb_only, args.build_cache, args.list_candidates, args.candidate_id is not None]) > 1:
        parser.error("Choose one viewing or cache operation.")

    metadata = json.loads((args.input / "metadata.json").read_text(encoding="utf-8"))
    K = pinhole_intrinsics(metadata["height"], metadata["width"], metadata["hfov"])
    frame_count = metadata["frame_count"]
    if frame_count < 1 or (args.frame is not None and not 0 <= args.frame < frame_count):
        parser.error(f"Expected a frame in [0, {frame_count - 1}] for {args.input}")

    if args.build_cache:
        frame_ids = range(frame_count) if args.frame is None else [args.frame]
        build_cache(args.input, frame_ids, K)
        return

    frame_id = frame_count - 1 if args.frame is None else args.frame
    if args.rgb_only:
        show_rgbd_frame(read_rgbd_frame(args.input, frame_id, K))
        return
    path = cache_path(args.input, frame_id)
    if not path.is_file():
        parser.error(f"Missing {path}. Run --build-cache --frame {frame_id} in the SAM2 environment.")

    frame = read_rgbd_frame(args.input, frame_id, K)
    # Object proposals use the voxel grid for indexing only.
    config = read_config(args)
    observations, sources = load_cached_observations(
        frame, path, VoxelMap(config["voxel_size_m"]), **depth_options(config)
    )
    if args.list_candidates:
        print(f"Frame {frame_id:04d}: {len(sources)} candidates with valid 3D points")
        for source in sources:
            print(f"{source['candidate_id']:3d}: bbox={source['bbox_xyxy']} points={source['valid_point_count']}")
        return

    if args.candidate_id is not None:
        for index, source in enumerate(sources):
            if source["candidate_id"] == args.candidate_id:
                observations, sources = observations[index:index + 1], sources[index:index + 1]
                break
        else:
            parser.error(f"Candidate {args.candidate_id} has no 3D observation in frame {frame_id}")

    background = frame if frame_id == 0 else read_rgbd_frame(args.input, 0, K)
    show_frame(background, observations, sources, frame)


if __name__ == "__main__":
    main()
