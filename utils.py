import base64
import io
from PIL import Image
import numpy as np
import os

def load_image(path):
    return np.array(Image.open(path).convert("RGB"))

def encode_image(image, raw=False):
    if not type(image) == np.ndarray:
        raise TypeError(f"Image type must be np.ndarray, get {type(image)}")
    buffer = io.BytesIO()
    Image.fromarray(image).convert("RGB").save(buffer, format="JPEG", quality=80)
    if raw:
        return buffer.getvalue()
    else:
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

def disable_proxy():
    for key in [
        "http_proxy", "https_proxy",
        "HTTP_PROXY", "HTTPS_PROXY",
        "all_proxy", "ALL_PROXY",
        "no_proxy", "NO_PROXY"
    ]:
        os.environ.pop(key, None)