# File: code/library/model_factory.py
from unet import UNet

def get_model(model_name, **kwargs):
    if model_name.lower() == "unet":
        return UNet()
    raise ValueError(f"Model {model_name} is not available in this repository.")