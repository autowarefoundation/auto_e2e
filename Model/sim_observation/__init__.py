"""The AutoE2E input contract shared by the closed-loop driver plugins.

``Model/plugins/alpasim_driver`` and ``Model/plugins/carla_driver`` each drive
the ego of a different simulator, but the model between them is the same, and
so are the tensors it expects. Both therefore build their observation here:
:mod:`sim_observation.rig` holds the camera rig a profile describes, and
:mod:`sim_observation.observation` the tensors themselves.

A plugin only supplies what its simulator alone knows: the camera tiles of the
seven history rows and ``t0``, and the ego poses at those times.
"""

from .observation import (
    CONTEXT_FRAMES,
    CURRENT_ROW,
    EGOMOTION_DT_S,
    EGOMOTION_SPAN_US,
    FRAME_TIMESTAMP_TOLERANCE_US,
    HISTORY_SPAN_US,
    IMAGE_MEAN,
    IMAGE_STD,
    AssembledInputs,
    ObservationAssembler,
    TileSource,
    as_rgb,
    camera_projections,
    egomotion_history,
    egomotion_sample_times_us,
    history_projections,
    normalize,
    tile_from_image,
    to_tensor,
)
from .rig import CameraCalibration, EgomotionRule, RigProfile

__all__ = [
    "AssembledInputs",
    "CONTEXT_FRAMES",
    "CURRENT_ROW",
    "CameraCalibration",
    "EGOMOTION_DT_S",
    "EGOMOTION_SPAN_US",
    "EgomotionRule",
    "FRAME_TIMESTAMP_TOLERANCE_US",
    "HISTORY_SPAN_US",
    "IMAGE_MEAN",
    "IMAGE_STD",
    "ObservationAssembler",
    "RigProfile",
    "TileSource",
    "as_rgb",
    "camera_projections",
    "egomotion_history",
    "egomotion_sample_times_us",
    "history_projections",
    "normalize",
    "tile_from_image",
    "to_tensor",
]
