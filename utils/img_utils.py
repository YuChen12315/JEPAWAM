import numpy as np
from PIL import Image

def load_bgr_image(path: str) -> Image.Image:
    """Load a disk image stored as BGR and return a PIL RGB image."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)[:, :, ::-1].copy()
    return Image.fromarray(arr)