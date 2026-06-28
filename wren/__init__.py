"""WREN -- Water Resource & NDMI modelling for the Csolnok field.

A small package that consolidates the preprocessing and models that previously
lived in two large notebooks:

* ``preprocessing`` -- crop NDMI rasters to the field of interest, null outside.
* ``interpolation`` -- IDW interpolation of weather-station point data.
* ``weather`` -- load/aggregate soil sensor data and match it to NDMI dates.
* ``datasets`` -- build model-ready tensors with masks for the null region.
* ``metrics`` -- masked MAE / PSNR / SSIM that ignore null pixels.
* ``models`` -- U-Net-LSTM (NDMI forecasting) and Transformer (soil prediction).
"""
from . import config  # noqa: F401

__all__ = [
    "config", "preprocessing", "interpolation", "weather",
    "datasets", "metrics", "models", "plotting", "baselines", "waterstress",
]
__version__ = "0.1.0"
