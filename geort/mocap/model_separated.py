"""Backward-compatible import path for separated IK checkpoints."""

from geort.export import GeoRTRetargetingModel, load_model

__all__ = ["GeoRTRetargetingModel", "load_model"]
