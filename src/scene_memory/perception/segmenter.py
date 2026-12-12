from pathlib import Path
import numpy as np
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

class SAMSegmenter:
    def __init__(self):
        checkpoint = str(
            Path(__file__).resolve().parents[3]
            / "third_party/sam2/checkpoints/sam2.1_hiera_base_plus.pt"
        )

        model = build_sam2(
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
            checkpoint,
            device="cuda",
        )

        generator = SAM2AutomaticMaskGenerator(
            model=model,
            points_per_side=48,
            points_per_batch=128,
            pred_iou_thresh=0.7,
            stability_score_thresh=0.92,
            stability_score_offset=0.7,
            crop_n_layers=0,
            box_nms_thresh=0.7,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=25.0,
            use_m2m=False,
        )

        self.checkpoint = checkpoint
        self.model = model
        self.generator = generator

    def generate(self, rgb: np.ndarray) -> list[dict]:
        """
        segment rgb image into masks.

        Args:
            rgb: H*W*3 uint8 RGB
        Returns:
            candidate masks in original image resolution.
        """
        masks = self.generator.generate(rgb[..., :3])
        outputs = []
        for candidate_id, mask in enumerate(masks):
            output = {}
            output["candidate_id"] = candidate_id
            binary_mask = mask["segmentation"]
            output["mask"] = binary_mask
            ys, xs = np.nonzero(binary_mask)

            if len(xs) == 0:
                continue

            output["bbox_xyxy"] = [
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1,
            ]
            output["area"] = mask["area"]
            output["predicted_iou"] = mask["predicted_iou"]
            output["stability_score"] = mask["stability_score"]

            outputs.append(output)

        return outputs
