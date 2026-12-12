import numpy as np

def pinhole_intrinsics(height, width, fov):
    fov = np.deg2rad(fov)
    f_x = width / (2 * np.tan(fov / 2))
    f_y = f_x
    c_x = width / 2
    c_y = height / 2
    K = np.array([
        [f_x, 0, c_x],
        [0, f_y, c_y],
        [0, 0, 1]
    ])
    return K

def rgbd_to_pointcloud(rgb, depth, K):
    """
    Args:
        rgb: npndarrays
        depth: npndarrays
        K: camera intrinsics
    Returns:
        points: npndarrays, 3D point coordinates in camera coordinate
        colors: npndarrays
    """
    H, W = depth.shape

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    u, v = np.meshgrid(
        np.arange(W),
        np.arange(H)
    )

    Z = depth

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    points = np.stack(
        (X, Y, Z),
        axis=-1
    )

    valid = np.isfinite(Z) & (Z > 0)

    # Habitat color frames may include alpha; point colors only use RGB.
    colors = rgb[..., :3][valid].astype(np.float64) / 255.0
    return points[valid], colors
