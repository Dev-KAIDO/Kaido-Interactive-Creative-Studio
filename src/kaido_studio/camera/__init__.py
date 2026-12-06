"""Camera management module exports."""

from kaido_studio.camera.manager import (
    CameraManager,
    FrameSource,
    OpenCVCameraSource,
    SyntheticFrameSource,
)

__all__ = [
    "CameraManager",
    "FrameSource",
    "OpenCVCameraSource",
    "SyntheticFrameSource",
]
