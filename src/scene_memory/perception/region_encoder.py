import numpy as np
import clip
import torch
from PIL import Image

class RegionEncoder:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        self.model.eval()

    def encode_regions(
        self,
        rgb: np.ndarray,
        boxes_xyxy: list,
        *,
        mask: list = None
    ) -> np.ndarray:
        """
        Returns:
            N*D normalized feature
        """
        inputs = []
        if mask is not None:
            for box, mask in zip(boxes_xyxy, mask):
                x1, y1, x2, y2 = box
                crop = rgb[y1:y2, x1:x2, :]
                crop_mask = mask[y1:y2, x1:x2]   # (h, w)，bool

                masked_crop = np.where(
                    crop_mask[..., None],   # (h, w, 1)
                    crop,
                    np.uint8(127),  # grey
                )
                input = Image.fromarray(masked_crop)
                inputs.append(self.preprocess(input))
        else:
            for box in boxes_xyxy:
                x1, y1, x2, y2 = box
                input = Image.fromarray(rgb[y1:y2, x1:x2, :])
                inputs.append(self.preprocess(input))
        image_inputs = torch.stack(inputs).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image_inputs).float()
        image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy()

    def encode_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """
        Returns:
            M*D normalized feature
        """
        text_tokens = clip.tokenize(texts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()
