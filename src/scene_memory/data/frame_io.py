import json
from pathlib import Path

import numpy as np

from scene_memory.geometry.camera import pinhole_intrinsics
from scene_memory.geometry.transforms import habitat_pose_to_opencv
from scene_memory.memory.frame import RGBDFrame

def save_frame(path, rgb, depth, position, quaternion):
    np.savez_compressed(
        path,
        rgb=rgb,
        depth=depth,
        position=position,
        quaternion_xyzw=quaternion
    )


def load_frame(path):
    with np.load(path) as data:
        frame = {
            "rgb": data["rgb"],
            "depth": data["depth"],
            "position": data["position"],
            "quaternion": data["quaternion_xyzw"]
        }

    return frame


def read_rgbd_frame(sequence_dir, frame_id: int, K=None) -> RGBDFrame:
    """Load a saved Habitat frame with OpenCV intrinsics and a world pose."""
    sequence_dir = Path(sequence_dir)
    if K is None:
        metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
        K = pinhole_intrinsics(metadata["height"], metadata["width"], metadata["hfov"])

    frame = load_frame(sequence_dir / f"frame_{frame_id:04d}.npz")
    return RGBDFrame(
        frame_id=frame_id,
        rgb=frame["rgb"][..., :3],
        depth=frame["depth"],
        K=K,
        T_wc=habitat_pose_to_opencv(frame["position"], frame["quaternion"]),
    )
