from dataclasses import dataclass
import numpy as np

@dataclass
class RGBDFrame:
    frame_id: int
    rgb: np.ndarray
    depth: np.ndarray   # should be meters
    K: np.ndarray
    T_wc: np.ndarray    # transform matrix for opencv camera coordinates to habitat world coordinates
