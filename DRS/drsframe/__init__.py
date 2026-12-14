"""drsframe: Defensive Response, frame by frame.

Pipeline: SkillCorner tracking -> defensive geometry (time-to-intercept, marking) ->
exposure X(t) -> expected exposure Xhat(t) from the attack alone (GroupKFold) ->
response R(t) = Xhat - X -> attacks suffered, with danger as a z-score ->
within-match ranking (episodes, teams) -> 2D video.
"""
from .config import Config
from .pipeline import Result, run_pipeline

__all__ = ["Config", "Result", "run_pipeline"]
__version__ = "0.3.0"
