"""Preview a saved RGB-D frame as a colored point cloud in Open3D."""

import argparse
from pathlib import Path

from scene_memory.data.frame_io import read_rgbd_frame
from scene_memory.geometry.camera import rgbd_to_pointcloud
from scene_memory.geometry.transforms import transform_points
from scene_memory.memory.frame import RGBDFrame


def rgbd_frame_to_open3d(frame: RGBDFrame):
    """Build a colored Open3D point cloud in the frame's world coordinates."""
    import open3d as o3d

    points, colors = rgbd_to_pointcloud(frame.rgb, frame.depth, frame.K)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(transform_points(points, frame.T_wc))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def show_rgbd_frame(frame: RGBDFrame) -> None:
    """Open a point cloud viewer oriented along the captured camera axes."""
    import open3d as o3d

    cloud = rgbd_frame_to_open3d(frame)
    if not cloud.has_points():
        raise ValueError(f"Frame {frame.frame_id:04d} has no valid depth pixels.")
    o3d.visualization.draw_geometries(
        [cloud],
        window_name=f"RGB-D frame {frame.frame_id:04d}",
        front=-frame.T_wc[:3, 2],
        up=-frame.T_wc[:3, 1],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Saved RGB-D sequence directory.")
    parser.add_argument("--frame", type=int, required=True, help="Zero-based frame ID.")
    args = parser.parse_args()

    try:
        frame = read_rgbd_frame(args.input, args.frame)
        show_rgbd_frame(frame)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
