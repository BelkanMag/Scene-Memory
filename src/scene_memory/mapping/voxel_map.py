from dataclasses import dataclass
import numpy as np

@dataclass
class VoxelData:
    position: np.ndarray
    color: np.ndarray
    observation_count: int
    feature_sum: np.ndarray
    point_count: int = 0
    feature_count: int = 0


class VoxelMap:
    def __init__(self, voxel_size=0.05):
        self.voxel_size = voxel_size
        self.origin = np.zeros(3)
        self.voxels = {}

    def world_to_voxel(self, points):
        """Convert world coordinates to integer voxel indices."""
        return np.floor(
            (points - self.origin) / self.voxel_size
        ).astype(np.int64)

    def voxel_to_world(self, indices):
        """Convert voxel centers to world coordinates."""
        return self.origin + self.voxel_size * (indices + 0.5)

    def integrate_geometry(self, points, colors):
        """
        Integrate one frame of world-coordinate point observations.

        Args:
            points: (N, 3) array of 3D world coordinates.
            colors: (N, 3) array of RGB colors in [0, 1].

        Behavior:
            1. Convert points to voxel indices.
            2. Group points belonging to the same voxel.
            3. Compute mean position and color per group.
            4. Create or update VoxelData using frame-wise averaging.
            5. Update observation_count and point_count.

        Returns:
            None.

        An empty frame should leave the map unchanged.
        """
        # Step 1: Voxelization
        voxel_indices = self.world_to_voxel(points)

        voxel_list, inverse_index, num_points = np.unique(
            voxel_indices,
            axis=0,
            return_inverse=True,
            return_counts=True
        )

        # Step 2: Grouping
        M = len(voxel_list)

        position_sums = np.column_stack([
            np.bincount(
                inverse_index,
                weights=points[:, axis],
                minlength=M
            )
            for axis in range(3)
        ])

        mean_positions = position_sums / num_points[:, None]

        color_sums = np.column_stack([
            np.bincount(
                inverse_index,
                weights=colors[:, axis],
                minlength=M
            )
            for axis in range(3)
        ])

        mean_colors = color_sums / num_points[:, None]

        # Step 3: Fusion
        for j in range(M):

            key = tuple(voxel_list[j])

            mean_position = mean_positions[j]

            mean_color = mean_colors[j]


            if key not in self.voxels:

                self.voxels[key] = VoxelData(
                position=mean_position,
                color=mean_color,
                observation_count=1,
                point_count=num_points[j],
                feature_sum=None
            )

            else:

                voxel: VoxelData = self.voxels[key]
                n = voxel.observation_count
                voxel.position = (
                    n * voxel.position + mean_position
                ) / (n + 1)
                voxel.color = (
                    n * voxel.color + mean_color
                ) / (n + 1)
                voxel.observation_count += 1
                voxel.point_count += num_points[j]


    def integrate_features(self, points_world, point_features):
        frame_features = {}

        for point, feature in zip(
            points_world,
            point_features
        ):
            voxel_idx = tuple(self.world_to_voxel(point))

            if voxel_idx not in frame_features:
                frame_features[voxel_idx] = []

            frame_features[voxel_idx].append(
                feature
            )

        for voxel_idx, features in frame_features.items():

            mean_feature = np.mean(
                features,
                axis=0
            )

            norm = np.linalg.norm(
                mean_feature
            )

            if norm < 1e-8:
                continue        # avoid ZeroDivision error

            mean_feature = (
                mean_feature / norm
            )

            voxel = self.voxels[voxel_idx]

            if voxel.feature_sum is None:       # initialize feature sum if first time
                voxel.feature_sum = np.zeros_like(mean_feature)

            voxel.feature_sum += mean_feature
            voxel.feature_count += 1

    def integrate_frame(self, points_world, colors, features):
        self.integrate_geometry(points_world, colors)

        self.integrate_features(points_world, features)

    def query_point(self, point):
        """
        Query the voxel containing a world-coordinate point.

        Args:
            point: (3,) array.

        Returns:
            VoxelData if the voxel exists, otherwise None.
        """
        indices = tuple(self.world_to_voxel(point))
        return self.voxels.get(indices)

    def query_feature(self, text_feature):
        """
        Compare a semantic query feature with all voxels.

        Args:
            text_feature: (D,) normalized or unnormalized feature.

        Returns:
            positions:    (N, 3)
            similarities: (N,)
        """
        text_feature = np.asarray(text_feature, dtype=np.float32)

        norm = np.linalg.norm(text_feature)

        if norm < 1e-8:
            raise ValueError("Invalid text feature.")

        text_feature = text_feature / norm

        positions = []
        similarities = []

        for voxel_idx, voxel in self.voxels.items():

            if voxel.feature_count == 0:
                continue

            feature = voxel.feature_sum / voxel.feature_count

            feature_norm = np.linalg.norm(feature)

            if feature_norm < 1e-8:
                continue

            feature = feature / feature_norm

            similarity = np.dot(
                feature,
                text_feature
            )

            positions.append(
                self.voxel_to_world(np.asarray(voxel_idx))
            )

            similarities.append(similarity)

        return (np.asarray(positions), np.asarray(similarities))


    def to_arrays(self):
        """
        Convert the voxel map into (N, 3) points and colors arrays.

        Each stored voxel contributes one point using its
        fused position and color.

        Returns:
            positions: np.array
            colors: np.array.
            Returns empty arrays if the map is empty.
        """
        voxels = self.voxels.values()
        positions = []
        colors = []

        for voxel in voxels:
            positions.append(voxel.position)
            colors.append(voxel.color)

        positions = np.asarray(positions).reshape(-1, 3)
        colors = np.asarray(colors).reshape(-1, 3)

        return positions, colors

    def stats(self):
        """
        Return statistics about the current voxel map.

        Returns:
            Dictionary containing:
                voxel_count
                total_points
                total_observations
        """
        voxels = self.voxels.values()
        total_points = 0
        total_observations = 0

        for voxel in voxels:
            total_points += int(voxel.point_count)
            total_observations += voxel.observation_count

        return {"voxel_count": len(self.voxels), "total_points": total_points, "total_observations": total_observations}
