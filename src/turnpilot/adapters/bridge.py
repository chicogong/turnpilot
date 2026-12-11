"""Causal, side-effect-free observation bridge around TurnPolicy."""

from __future__ import annotations

from dataclasses import dataclass

from turnpilot.action_gate import ProvisionalActionGate
from turnpilot.models import (
    AcousticSignal,
    AudioQuality,
    Decision,
    DirectiveKind,
    HostState,
    SemanticSignal,
    TranscriptSignal,
    TurnRef,
)
from turnpilot.policy import TurnPolicy, decision_is_current


@dataclass(frozen=True, slots=True)
class BridgeSnapshot:
    """Immutable causal snapshot produced by TurnBridge for auditing or replay."""

    host: HostState
    acoustic: AcousticSignal
    transcript: TranscriptSignal | None
    semantic: SemanticSignal | None
    decision: Decision
    is_current: bool


class TurnBridge:
    """Translate host events into causal TurnPilot signals without owning host state.

    The host remains the sole owner of session lifecycle, turn identity (`TurnRef`),
    playback, and cancellation. `TurnBridge` only tracks causal timing deltas for
    the active `TurnRef` and delegates every decision to `TurnPolicy` (or an
    optional `ProvisionalActionGate`).
    """

    def __init__(
        self,
        policy: TurnPolicy | None = None,
        *,
        gate: ProvisionalActionGate | None = None,
        session_active: bool = True,
    ) -> None:
        if gate is not None:
            self.gate: ProvisionalActionGate | None = gate
            self.policy: TurnPolicy = gate.policy
        else:
            self.policy = policy or TurnPolicy()
            self.gate = None

        self._session_active = session_active
        self._ref: TurnRef | None = None

        # Acoustic state for the active turn
        self._speech_active = False
        self._near_end_speech = False
        self._echo_likely = False
        self._audio_quality = AudioQuality.UNKNOWN
        self._speech_started_ms: int | None = None
        self._pause_started_ms: int | None = None
        self._last_acoustic_ms: int | None = None
        self._last_speech_duration_ms = 0

        # Host playback / idle flags
        self._assistant_speaking = False
        self._asked_question = False
        self._tool_running = False
        self._allow_nudge = False
        self._nudge_count = 0
        self._idle_started_ms: int | None = None

        # Transcript & semantic observations
        self._transcript: TranscriptSignal | None = None
        self._next_revision = 1
        self._semantic: SemanticSignal | None = None
        self._semantic_requested_at_ms: int | None = None

    @property
    def ref(self) -> TurnRef | None:
        return self._ref

    def set_session_active(self, active: bool) -> None:
        self._session_active = active
        if not active and self.gate is not None:
            self.gate.reset()

    def begin_turn(self, ref: TurnRef, *, now_ms: int) -> None:
        """Bind subsequent causal observations to a host-supplied TurnRef."""
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        if self._ref == ref:
            return
        self._ref = ref
        self._speech_active = False
        self._near_end_speech = False
        self._echo_likely = False
        self._audio_quality = AudioQuality.UNKNOWN
        self._speech_started_ms = None
        self._pause_started_ms = None
        self._last_acoustic_ms = now_ms
        self._last_speech_duration_ms = 0
        self._idle_started_ms = now_ms
        self._transcript = None
        self._next_revision = 1
        self._semantic = None
        self._semantic_requested_at_ms = None
        if self.gate is not None:
            self.gate.reset()

    def on_vad(
        self,
        now_ms: int,
        *,
        speech_active: bool,
        near_end_speech: bool | None = None,
        echo_likely: bool = False,
        audio_quality: AudioQuality | None = None,
    ) -> None:
        """Record a causal VAD / acoustic frame observation."""
        self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        if self._last_acoustic_ms is not None and now_ms < self._last_acoustic_ms:
            # Ignore out-of-order acoustic frames to preserve causality.
            return

        if audio_quality is not None:
            self._audio_quality = audio_quality
        self._echo_likely = echo_likely

        if speech_active:
            if not self._speech_active:
                self._speech_started_ms = now_ms
            self._speech_active = True
            self._near_end_speech = (
                near_end_speech if near_end_speech is not None else not echo_likely
            )
            self._pause_started_ms = None
            self._idle_started_ms = None
            if self._speech_started_ms is not None:
                self._last_speech_duration_ms = max(0, now_ms - self._speech_started_ms)
        else:
            was_speaking = self._speech_active
            if was_speaking and self._speech_started_ms is not None:
                self._last_speech_duration_ms = max(0, now_ms - self._speech_started_ms)
                self._pause_started_ms = now_ms
            self._speech_active = False
            self._near_end_speech = False
            self._speech_started_ms = None
            if self._pause_started_ms is None and self._idle_started_ms is None:
                self._idle_started_ms = now_ms

        self._last_acoustic_ms = now_ms

        if self.gate is not None and not self._speech_active and self._pause_started_ms is not None:
            host = self._build_host_state(now_ms)
            acoustic = self._build_acoustic_signal(now_ms)
            self.gate.arm(host, acoustic)

    def on_transcript(
        self,
        now_ms: int,
        text: str,
        *,
        is_final: bool = False,
        revision: int | None = None,
    ) -> TranscriptSignal | None:
        """Record a causal ASR partial or final transcript update."""
        ref = self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")

        if revision is None:
            rev = self._next_revision
            self._next_revision += 1
        else:
            if revision < 0:
                raise ValueError("revision must be non-negative")
            if self._transcript is not None and revision < self._transcript.revision:
                # Reject stale revision.
                return None
            rev = revision
            self._next_revision = max(self._next_revision, rev + 1)

        if self._transcript is not None and now_ms < self._transcript.available_at_ms:
            return None

        signal = TranscriptSignal(
            ref=ref,
            available_at_ms=now_ms,
            revision=rev,
            text=text,
            is_final=is_final,
        )
        self._transcript = signal
        return signal

    def on_semantic(
        self,
        now_ms: int,
        *,
        complete_probability: float,
        clarification_probability: float = 0.0,
        backchannel_probability: float = 0.0,
        response_probability: float | None = None,
        transcript_revision: int | None = None,
        model: str = "external-semantic",
        requested_at_ms: int | None = None,
    ) -> SemanticSignal | None:
        """Record a causal semantic turn-end / intent judgment tied to a transcript revision."""
        ref = self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        if transcript_revision is None:
            if self._transcript is None:
                return None
            transcript_revision = self._transcript.revision

        signal = SemanticSignal(
            ref=ref,
            received_at_ms=now_ms,
            transcript_revision=transcript_revision,
            complete_probability=complete_probability,
            clarification_probability=clarification_probability,
            backchannel_probability=backchannel_probability,
            response_probability=response_probability,
            model=model,
        )
        self._semantic = signal
        self._semantic_requested_at_ms = requested_at_ms
        return signal

    def on_assistant_state(
        self,
        now_ms: int,
        *,
        speaking: bool,
        asked_question: bool | None = None,
        tool_running: bool | None = None,
        allow_nudge: bool | None = None,
        nudge_count: int | None = None,
    ) -> None:
        """Update host-reported assistant playback, question, and tool flags."""
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        was_speaking = self._assistant_speaking
        self._assistant_speaking = speaking
        if asked_question is not None:
            self._asked_question = asked_question
        if tool_running is not None:
            self._tool_running = tool_running
        if allow_nudge is not None:
            self._allow_nudge = allow_nudge
        if nudge_count is not None:
            self._nudge_count = nudge_count

        if was_speaking and not speaking and not self._speech_active:
            self._idle_started_ms = now_ms
        elif speaking:
            self._idle_started_ms = None

    def evaluate(self, now_ms: int, *, input_backlogged: bool = False) -> Decision:
        """Evaluate the current causal state and return a side-effect-free Decision."""
        return self.snapshot(now_ms, input_backlogged=input_backlogged).decision

    def snapshot(self, now_ms: int, *, input_backlogged: bool = False) -> BridgeSnapshot:
        """Evaluate and return the full causal observation bundle plus decision."""
        self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")

        host = self._build_host_state(now_ms)
        acoustic = self._build_acoustic_signal(now_ms)
        if self.gate is not None:
            decision = self.gate.decide(
                host,
                acoustic,
                self._transcript,
                self._semantic,
                input_backlogged=input_backlogged,
                semantic_requested_at_ms=self._semantic_requested_at_ms,
            )
        else:
            if input_backlogged:
                decision = Decision(
                    ref=host.ref,
                    kind=DirectiveKind.WAIT,
                    reason="input_backlogged",
                    decided_at_ms=host.now_ms,
                    expires_at_ms=host.now_ms + self.policy.config.decision_ttl_ms,
                )
            else:
                decision = self.policy.decide(host, acoustic, self._transcript, self._semantic)

        return BridgeSnapshot(
            host=host,
            acoustic=acoustic,
            transcript=self._transcript,
            semantic=self._semantic,
            decision=decision,
            is_current=decision_is_current(decision, host),
        )

    def _require_turn(self) -> TurnRef:
        if self._ref is None:
            raise RuntimeError("begin_turn(ref, now_ms=...) must be called before recording events")
        return self._ref

    def _build_host_state(self, now_ms: int) -> HostState:
        ref = self._require_turn()
        idle_ms = 0
        if (
            self._idle_started_ms is not None
            and not self._speech_active
            and not self._assistant_speaking
            and self._pause_started_ms is None
        ):
            idle_ms = max(0, now_ms - self._idle_started_ms)

        return HostState(
            ref=ref,
            now_ms=now_ms,
            session_active=self._session_active,
            assistant_speaking=self._assistant_speaking,
            asked_question=self._asked_question,
            tool_running=self._tool_running,
            idle_duration_ms=idle_ms,
            nudge_count=self._nudge_count,
            allow_nudge=self._allow_nudge,
        )

    def _build_acoustic_signal(self, now_ms: int) -> AcousticSignal:
        ref = self._require_turn()
        observed_at = self._last_acoustic_ms if self._last_acoustic_ms is not None else now_ms

        speech_duration_ms = self._last_speech_duration_ms
        if self._speech_active and self._speech_started_ms is not None:
            speech_duration_ms = max(0, now_ms - self._speech_started_ms)

        pause_duration_ms: int | None = None
        if not self._speech_active and self._pause_started_ms is not None:
            pause_duration_ms = max(0, now_ms - self._pause_started_ms)

        # Keep observed_at fresh when caller ticks without an intervening VAD change,
        # while still allowing stale-acoustic tests if observed_at lags beyond max_acoustic_age_ms.
        return AcousticSignal(
            ref=ref,
            observed_at_ms=observed_at,
            speech_active=self._speech_active,
            near_end_speech=self._near_end_speech,
            echo_likely=self._echo_likely,
            speech_duration_ms=speech_duration_ms,
            pause_duration_ms=pause_duration_ms,
            audio_quality=self._audio_quality,
        )
