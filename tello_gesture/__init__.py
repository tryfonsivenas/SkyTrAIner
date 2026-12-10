"""SkyTrAIner (library name tello_gesture): students teach a DJI Tello to follow their gestures.

Students teach a small model inside the app (the Teachable Machine idea,
without leaving the app), test it, and fly. The model learns from the 21 hand
keypoints that MediaPipe finds in each camera frame. Between the model and the
drone sits a chain of checks: a hand in view, confidence, stable frames, the
student's own test, and a safety envelope. Everything is
logged and explained afterwards.
The command-line tools from the first version (Teachable Machine TFLite
models) are still here. T.S: decide if we keep them for 1.0
"""

from .commands import Action, Command, GestureMap
from .stability import StabilityFilter, LabelRule
from .safety import SafetyEnvelope, Pose
from .drone import DryRunDrone, TelloDrone
from .model import GestureModel
from .logger import CsvLogger
from .controller import GestureController
from .handgate import HandGate, MediaPipeHandGate
from .preflight import ModelReport, check_model
from .policy import derive_rules
from .report import build_report

__version__ = "0.2.0"

__all__ = [
    "Action", "Command", "GestureMap", "StabilityFilter", "SafetyEnvelope",
    "Pose", "DryRunDrone", "TelloDrone", "GestureModel", "CsvLogger",
    "GestureController", "LabelRule", "HandGate", "MediaPipeHandGate", "ModelReport",
    "check_model", "derive_rules", "build_report",
]
