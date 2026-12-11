"""Zero-dependency, duck-typed Pipecat turn-taking adapter.

Maps Pipecat-style frame objects (by class name or explicit methods) into
`TurnBridge` observations and translates TurnPilot `Decision` directives into
side-effect-free `PipecatAction` recommendations. No `pipecat` import required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from turnpilot.action_gate import ProvisionalActionGate
from turnpilot.adapters.bridge import TurnBridge
from turnpilot.models import AudioQuality, Decision, DirectiveKind, TurnRef
from turnpilot.policy import TurnPolicy

ClarificationMode = Literal["none", "audio", "meaning"]


@dataclass(frozen=True, slots=True)
class PipecatAction:
    """Host-ready recommendation for a Pipecat FrameProcessor."""

    decision: Decision
    kind: DirectiveKind
    emit_user_turn_commit: bool
    emit_interruption: bool
    clarification_mode: ClarificationMode
    should_ignore: bool
    should_nudge: bool
    reason: str

    @classmethod
    def from_decision(cls, decision: Decision) -> PipecatAction:
        clarification: ClarificationMode = "none"
        if decision.kind is DirectiveKind.CLARIFY_AUDIO:
            clarification = "audio"
        elif decision.kind is DirectiveKind.CLARIFY_MEANING:
            clarification = "meaning"

        return cls(
            decision=decision,
            kind=decision.kind,
            emit_user_turn_commit=decision.kind is DirectiveKind.COMMIT_USER_TURN,
            emit_interruption=decision.kind is DirectiveKind.YIELD_ASSISTANT,
            clarification_mode=clarification,
            should_ignore=decision.kind is DirectiveKind.IGNORE_USER_TURN,
            should_nudge=decision.kind is DirectiveKind.NUDGE_USER,
            reason=decision.reason,
        )


class PipecatTurnAdapter:
    """Duck-typed adapter for Pipecat voice pipelines.

    Supports both direct method calls and duck-typed `on_frame(frame, now_ms=...)`
    dispatch for standard Pipecat frame class names:
    - `UserStartedSpeakingFrame` / `VADUserStartedSpeakingFrame`
    - `UserStoppedSpeakingFrame` / `VADUserStoppedSpeakingFrame`
    - `InterimTranscriptionFrame`
    - `TranscriptionFrame`
    - `BotStartedSpeakingFrame`
    - `BotStoppedSpeakingFrame`
    """

    def __init__(
        self,
        policy: TurnPolicy | None = None,
        *,
        gate: ProvisionalActionGate | None = None,
    ) -> None:
        self.bridge = TurnBridge(policy=policy, gate=gate)

    def begin_turn(self, ref: TurnRef, *, now_ms: int) -> None:
        self.bridge.begin_turn(ref, now_ms=now_ms)

    def on_frame(
        self,
        frame: object,
        *,
        now_ms: int,
        echo_likely: bool = False,
        audio_quality: AudioQuality | None = None,
    ) -> PipecatAction:
        """Ingest a Pipecat-compatible frame by duck-typed class name and evaluate."""
        name = type(frame).__name__

        if name in {"UserStartedSpeakingFrame", "VADUserStartedSpeakingFrame"}:
            self.bridge.on_vad(
                now_ms,
                speech_active=True,
                echo_likely=echo_likely,
                audio_quality=audio_quality,
            )
        elif name in {"UserStoppedSpeakingFrame", "VADUserStoppedSpeakingFrame"}:
            self.bridge.on_vad(
                now_ms,
                speech_active=False,
                echo_likely=echo_likely,
                audio_quality=audio_quality,
            )
        elif name == "InterimTranscriptionFrame":
            text = str(getattr(frame, "text", ""))
            self.bridge.on_transcript(now_ms, text, is_final=False)
        elif name == "TranscriptionFrame":
            text = str(getattr(frame, "text", ""))
            self.bridge.on_transcript(now_ms, text, is_final=True)
        elif name == "BotStartedSpeakingFrame":
            self.bridge.on_assistant_state(now_ms, speaking=True)
        elif name == "BotStoppedSpeakingFrame":
            asked_question = getattr(frame, "asked_question", None)
            self.bridge.on_assistant_state(
                now_ms,
                speaking=False,
                asked_question=asked_question if isinstance(asked_question, bool) else None,
            )

        return self.evaluate(now_ms=now_ms)

    def on_semantic(
        self,
        *,
        now_ms: int,
        complete_probability: float,
        clarification_probability: float = 0.0,
        backchannel_probability: float = 0.0,
        response_probability: float | None = None,
        transcript_revision: int | None = None,
        model: str = "external-semantic",
        requested_at_ms: int | None = None,
    ) -> PipecatAction:
        """Record an optional semantic turn-end judgment and re-evaluate."""
        self.bridge.on_semantic(
            now_ms,
            complete_probability=complete_probability,
            clarification_probability=clarification_probability,
            backchannel_probability=backchannel_probability,
            response_probability=response_probability,
            transcript_revision=transcript_revision,
            model=model,
            requested_at_ms=requested_at_ms,
        )
        return self.evaluate(now_ms=now_ms)

    def tick(
        self,
        *,
        now_ms: int,
        speech_active: bool | None = None,
        echo_likely: bool = False,
        audio_quality: AudioQuality | None = None,
        input_backlogged: bool = False,
    ) -> PipecatAction:
        """Advance clock (and optionally refresh VAD heartbeat) and evaluate."""
        if speech_active is not None:
            self.bridge.on_vad(
                now_ms,
                speech_active=speech_active,
                echo_likely=echo_likely,
                audio_quality=audio_quality,
            )
        return self.evaluate(now_ms=now_ms, input_backlogged=input_backlogged)

    def evaluate(self, *, now_ms: int, input_backlogged: bool = False) -> PipecatAction:
        decision = self.bridge.evaluate(now_ms, input_backlogged=input_backlogged)
        return PipecatAction.from_decision(decision)
