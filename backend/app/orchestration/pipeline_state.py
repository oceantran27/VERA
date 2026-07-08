"""
Pipeline State machine definitions.
Track pipeline execution states.
"""
from enum import Enum


class PipelineState(str, Enum):
    PENDING = "PENDING"
    DISCOVERING = "DISCOVERING"
    SYNTHESIZING = "SYNTHESIZING"
    VERIFYING = "VERIFYING"
    DONE = "DONE"
    FAILED = "FAILED"
