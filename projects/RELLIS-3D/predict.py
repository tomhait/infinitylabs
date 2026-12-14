"""Load the network once. predict() labels one RGB image.

The image is resized to 512×320, the class with the highest score is kept,
and that mask is expanded back to the original size.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import UNet, to_tensor

HEIGHT = 320
WIDTH = 512
_WEIGHTS = Path(__file__).resolve().parent / "weights" / "model.pt"

_model = UNet()
_model.load_state_dict(torch.load(_WEIGHTS, map_location="cpu", weights_only=True))
_model.eval()


def predict(image):
    """image: (H, W, 3), RGB uint8, NumPy array.

    Returns: semantic_mask: (H, W), uint8,
    task class IDs 0..6, at original image resolution.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("predict() expects an (H, W, 3) uint8 RGB array")
    height, width = image.shape[:2]
    small = np.asarray(Image.fromarray(image).resize((WIDTH, HEIGHT), Image.BILINEAR))
    tensor = to_tensor(small).unsqueeze(0)
    with torch.inference_mode():
        pred = _model(tensor).argmax(dim=1)[0].to(torch.uint8).numpy()
    full = Image.fromarray(pred, mode="L").resize((width, height), Image.NEAREST)
    return np.asarray(full)
