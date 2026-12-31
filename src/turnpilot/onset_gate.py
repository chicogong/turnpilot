"""Zero-dependency streaming Onset Gate runtime contract and hysteresis controller.

Maps 1-4 frame rolling timestamped acoustic/ASR windows and single-pass causal
marker probabilities (p_commit, p_clarify, p_backchannel, p_ignore) into standard
TurnPilot SemanticSignal instances with hysteresis trigger/release debouncing.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .models import SemanticSignal, TurnRef

_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_WHITESPACE_RE = re.compile(r"\s+")
_TERMINAL_PUNCT_RE = re.compile(r"[。！？!?…~～.,，；;:：]+$")


def normalize_onset_text(text: str, *, strip_terminal_punctuation: bool = False) -> str:
    """Normalize streaming ASR / transcript text without leaking spaces between CJK tokens."""
    collapsed = _WHITESPACE_RE.sub(" ", text).strip()
    collapsed = _CJK_SPACE_RE.sub("", collapsed)
    if strip_terminal_punctuation:
        collapsed = _TERMINAL_PUNCT_RE.sub("", collapsed).strip()
    return collapsed


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass(frozen=True, slots=True)
class OnsetWindowSlice:
    """One timestamped observation slice inside a 1-4 frame rolling onset window."""

    timestamp_ms: int
    transcript_revision: int
    text: str
    pause_ms: int
    speech_active: bool = False


@dataclass(frozen=True, slots=True)
class OnsetMarkerProbabilities:
    """Single-pass marker logits normalized to [0, 1] probabilities (no free-text generation)."""

    complete_probability: float
    clarification_probability: float = 0.0
    backchannel_probability: float = 0.0
    ignore_probability: float = 0.0
    latency_ms: float = 0.0
    model: str = "local-onset-gate"


@dataclass(frozen=True, slots=True)
class HysteresisConfig:
    """Dual-threshold hysteresis to prevent chatter around decision boundaries."""

    trigger_threshold: float = 0.40
    release_threshold: float = 0.30
    max_window_frames: int = 4

    def __post_init__(self) -> None:
        if not 0.0 < self.release_threshold < self.trigger_threshold <= 1.0:
            raise ValueError("Require 0 < release_threshold < trigger_threshold <= 1")
        if self.max_window_frames < 1 or self.max_window_frames > 8:
            raise ValueError("max_window_frames must be in [1, 8]")


@dataclass(frozen=True, slots=True)
class OnsetGateOutput:
    """Per-step onset gate output with edge-triggered firing and SemanticSignal projection."""

    fired: bool
    active: bool
    window_size: int
    signal: SemanticSignal
    reason: str


class StreamingOnsetGate:
    """Maintains a bounded rolling window (1-4 frames) and hysteresis onset trigger per turn."""

    def __init__(self, config: HysteresisConfig | None = None) -> None:
        self.config = config or HysteresisConfig()
        self._ref: TurnRef | None = None
        self._window: deque[OnsetWindowSlice] = deque(maxlen=self.config.max_window_frames)
        self._active = False
        self.fire_count = 0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def window(self) -> tuple[OnsetWindowSlice, ...]:
        return tuple(self._window)

    def reset(self) -> None:
        self._ref = None
        self._window.clear()
        self._active = False

    def observe(
        self,
        ref: TurnRef,
        frame: OnsetWindowSlice,
        probs: OnsetMarkerProbabilities,
    ) -> OnsetGateOutput:
        """Append one rolling window slice and evaluate edge-triggered hysteresis onset."""
        if self._ref != ref:
            self._ref = ref
            self._window.clear()
            self._active = False
        self._window.append(frame)

        p_commit = max(0.0, min(1.0, float(probs.complete_probability)))
        p_clarify = max(0.0, min(1.0, float(probs.clarification_probability)))
        p_backchannel = max(0.0, min(1.0, float(probs.backchannel_probability)))
        p_ignore = max(0.0, min(1.0, float(probs.ignore_probability)))
        p_response = max(0.0, min(1.0, 1.0 - p_ignore))

        fired = False
        if not self._active:
            if p_commit >= self.config.trigger_threshold:
                self._active = True
                fired = True
                self.fire_count += 1
                reason = "onset_triggered"
            else:
                reason = "below_trigger_threshold"
        else:
            if p_commit < self.config.release_threshold:
                self._active = False
                reason = "hysteresis_released"
            else:
                reason = "hysteresis_latched"

        signal = SemanticSignal(
            ref=ref,
            received_at_ms=frame.timestamp_ms,
            transcript_revision=frame.transcript_revision,
            complete_probability=p_commit,
            clarification_probability=p_clarify,
            backchannel_probability=p_backchannel,
            response_probability=p_response,
            model=probs.model,
        )
        return OnsetGateOutput(
            fired=fired,
            active=self._active,
            window_size=len(self._window),
            signal=signal,
            reason=reason,
        )


def format_onset_window_prompt(
    window: Sequence[OnsetWindowSlice],
    *,
    strip_terminal_punctuation: bool = False,
) -> str:
    """Format 1-4 causal rolling slices into a shift-invariant prompt for single-pass scoring."""
    if not 1 <= len(window) <= 8:
        raise ValueError("window must contain between 1 and 8 slices")
    t0 = window[0].timestamp_ms
    prev_t = -1
    lines: list[str] = []
    for item in window:
        if item.timestamp_ms < 0 or item.timestamp_ms < prev_t:
            raise ValueError("window timestamps must be non-negative and non-decreasing")
        if item.pause_ms < 0:
            raise ValueError("pause_ms must be non-negative")
        prev_t = item.timestamp_ms
        dt_ms = item.timestamp_ms - t0
        state = "speech" if item.speech_active else f"pause={item.pause_ms}ms"
        text = normalize_onset_text(
            item.text, strip_terminal_punctuation=strip_terminal_punctuation
        )
        lines.append(f"[+{dt_ms}ms rev={item.transcript_revision} {state}] {text}")
    return "\n".join(lines) + "\n->"


def marker_logits_to_probabilities(
    logits: Sequence[float],
    *,
    latency_ms: float = 0.0,
    model: str = "local-onset-gate",
) -> OnsetMarkerProbabilities:
    """Convert 4 causal marker logits [commit, clarify, backchannel, ignore] to probabilities."""
    if len(logits) != 4:
        raise ValueError("expected exactly 4 marker logits")
    probs = []
    for raw in logits:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("marker logits must be finite")
        probs.append(_sigmoid(val))
    return OnsetMarkerProbabilities(
        complete_probability=probs[0],
        clarification_probability=probs[1],
        backchannel_probability=probs[2],
        ignore_probability=probs[3],
        latency_ms=max(0.0, float(latency_ms)),
        model=model,
    )


class OnsetMarkerScorer(Protocol):
    """Single-pass scorer consuming 1-4 causal OnsetWindowSlice entries."""

    def score_window(self, window: Sequence[OnsetWindowSlice]) -> OnsetMarkerProbabilities: ...


class CausalOnsetRunner:
    """Pair a single-pass marker scorer with StreamingOnsetGate hysteresis per turn."""

    def __init__(
        self,
        scorer: OnsetMarkerScorer,
        config: HysteresisConfig | None = None,
    ) -> None:
        self.scorer = scorer
        self.gate = StreamingOnsetGate(config)
        self._ref: TurnRef | None = None
        self._window: deque[OnsetWindowSlice] = deque(maxlen=self.gate.config.max_window_frames)

    def reset(self) -> None:
        self._ref = None
        self._window.clear()
        self.gate.reset()

    def observe_slice(self, ref: TurnRef, slice_obs: OnsetWindowSlice) -> OnsetGateOutput:
        """Append one causal slice, score the 1-4 window once, and apply hysteresis."""
        if self._ref != ref:
            self._ref = ref
            self._window.clear()
        self._window.append(slice_obs)
        probs = self.scorer.score_window(tuple(self._window))
        return self.gate.observe(ref, slice_obs, probs)
