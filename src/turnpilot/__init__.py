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
    "CausalOnsetRunner",
    "Decision",
    "DirectiveKind",
    "HostState",
    "HysteresisConfig",
    "NoiseVetoSignal",
    "OnsetGateOutput",
    "OnsetMarkerProbabilities",
    "OnsetMarkerScorer",
    "OnsetWindowSlice",
    "StreamingOnsetGate",
    "PolicyConfig",
    "SemanticSignal",
    "TranscriptSignal",
    "TurnPolicy",
    "TurnRef",
    "decision_is_current",
    "format_onset_window_prompt",
    "marker_logits_to_probabilities",
    "normalize_onset_text",
]

from .onset_gate import (
    CausalOnsetRunner,
    HysteresisConfig,
    OnsetGateOutput,
    OnsetMarkerProbabilities,
    OnsetMarkerScorer,
    OnsetWindowSlice,
    StreamingOnsetGate,
    format_onset_window_prompt,
    marker_logits_to_probabilities,
    normalize_onset_text,
)
