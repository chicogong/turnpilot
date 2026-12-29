"""Provider-neutral conversation-timing decisions.

No acoustic model, ASR, or transport is imported by the core package.
"""

from turnpilot.models import (
    AcousticSignal,
    AudioQuality,
    Decision,
    DirectiveKind,
    HostState,
    NoiseVetoSignal,
    SemanticSignal,
    TranscriptSignal,
    TurnRef,
)
from turnpilot.policy import PolicyConfig, TurnPolicy, decision_is_current

__all__ = [
    "AcousticSignal",
    "AudioQuality",
    "Decision",
    "DirectiveKind",
    "HostState",
    "HysteresisConfig",
    "NoiseVetoSignal",
    "OnsetGateOutput",
    "OnsetMarkerProbabilities",
    "OnsetWindowSlice",
    "StreamingOnsetGate",
    "PolicyConfig",
    "SemanticSignal",
    "TranscriptSignal",
    "TurnPolicy",
    "TurnRef",
    "decision_is_current",
]

from .onset_gate import (
    HysteresisConfig,
    OnsetGateOutput,
    OnsetMarkerProbabilities,
    OnsetWindowSlice,
    StreamingOnsetGate,
)
