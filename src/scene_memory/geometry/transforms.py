import numpy as np
from scipy.spatial.transform import Rotation

def pose_to_matrix(translation, quaternion):
    """
    Return T_wc
    """
    R = Rotation.from_quat(quaternion).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = translation

    return T

def transform_points(points, T):
    R = T[:3, :3]
    t = T[:3, 3]

    return points @ R.T + t

def invert_transform(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T@t

    return T_inv

def habitat_pose_to_opencv(position, quaternion):
    """Transform sensor pose using habitat coordinates convention into sensor pose using opencv coordinates convention.

    Formula: T_wc = T_wh * T_hc"""
    T_habitat = pose_to_matrix(position, quaternion)
    T_convert = np.diag([1, -1, -1, 1])

    return T_habitat @ T_convert
