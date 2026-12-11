"""Zero-dependency, duck-typed LiveKit Agents turn-handling adapter.

Maps LiveKit-style VAD, STT, and agent-state events into `TurnBridge`
observations and returns side-effect-free `LiveKitTurnAction` recommendations.
Contains zero LiveKit source code or model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from turnpilot.action_gate import ProvisionalActionGate
from turnpilot.adapters.bridge import TurnBridge
from turnpilot.models import AudioQuality, Decision, DirectiveKind, TurnRef
from turnpilot.policy import TurnPolicy

ClarificationMode = Literal["none", "audio", "meaning"]
AgentStateName = Literal["initializing", "listening", "thinking", "speaking"]


@dataclass(frozen=True, slots=True)
class LiveKitTurnAction:
    """Host-ready recommendation for a LiveKit Agents turn-handling loop."""

    decision: Decision
    kind: DirectiveKind
    should_commit: bool
    should_interrupt: bool
    should_ignore: bool
    clarification_mode: ClarificationMode
    should_nudge: bool
    suggested_wait_ms: int
    reason: str


class LiveKitTurnAdapter:
    """Duck-typed turn-handling adapter for LiveKit Agents pipelines.

    Hosts forward VAD (`on_user_speech_started`, `on_user_speech_stopped`),
    STT (`on_interim_transcript`, `on_final_transcript`), agent playback state
    (`on_agent_state_changed`), and optional semantic scores (`on_semantic_score`),
    then inspect the returned `LiveKitTurnAction` before committing or interrupting.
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

    def on_user_speech_started(
        self,
        *,
        now_ms: int,
        echo_likely: bool = False,
        audio_quality: AudioQuality | None = None,
    ) -> LiveKitTurnAction:
        self.bridge.on_vad(
            now_ms,
            speech_active=True,
            echo_likely=echo_likely,
            audio_quality=audio_quality,
        )
        return self.poll(now_ms=now_ms)

    def on_user_speech_stopped(
        self,
        *,
        now_ms: int,
        audio_quality: AudioQuality | None = None,
    ) -> LiveKitTurnAction:
        self.bridge.on_vad(
            now_ms,
            speech_active=False,
            audio_quality=audio_quality,
        )
        return self.poll(now_ms=now_ms)

    def on_interim_transcript(
        self,
        text: str,
        *,
        now_ms: int,
        revision: int | None = None,
    ) -> LiveKitTurnAction:
        self.bridge.on_transcript(now_ms, text, is_final=False, revision=revision)
        return self.poll(now_ms=now_ms)

    def on_final_transcript(
        self,
        text: str,
        *,
        now_ms: int,
        revision: int | None = None,
    ) -> LiveKitTurnAction:
        self.bridge.on_transcript(now_ms, text, is_final=True, revision=revision)
        return self.poll(now_ms=now_ms)

    def on_agent_state_changed(
        self,
        state: AgentStateName,
        *,
        now_ms: int,
        asked_question: bool | None = None,
        allow_nudge: bool | None = None,
    ) -> LiveKitTurnAction:
        self.bridge.on_assistant_state(
            now_ms,
            speaking=(state == "speaking"),
            asked_question=asked_question,
            tool_running=(state == "thinking"),
            allow_nudge=allow_nudge,
        )
        return self.poll(now_ms=now_ms)

    def on_semantic_score(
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
    ) -> LiveKitTurnAction:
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
        return self.poll(now_ms=now_ms)

    def poll(
        self,
        *,
        now_ms: int,
        speech_active: bool | None = None,
        echo_likely: bool = False,
        audio_quality: AudioQuality | None = None,
        input_backlogged: bool = False,
    ) -> LiveKitTurnAction:
        """Evaluate current turn state and compute a suggested wait hint when holding."""
        if speech_active is not None:
            self.bridge.on_vad(
                now_ms,
                speech_active=speech_active,
                echo_likely=echo_likely,
                audio_quality=audio_quality,
            )
        snap = self.bridge.snapshot(now_ms, input_backlogged=input_backlogged)
        decision = snap.decision
        cfg = self.bridge.policy.config

        suggested_wait_ms = 0
        if decision.kind is DirectiveKind.WAIT:
            pause = snap.acoustic.pause_duration_ms
            if decision.reason == "minimum_pause" and pause is not None:
                suggested_wait_ms = max(0, cfg.min_pause_ms - pause)
            elif decision.reason == "acoustic_fallback_wait" and pause is not None:
                suggested_wait_ms = max(0, cfg.baseline_pause_ms - pause)
            elif decision.reason == "semantic_hold" and pause is not None:
                suggested_wait_ms = max(0, cfg.max_pause_ms - pause)
            elif decision.reason == "short_overlap":
                suggested_wait_ms = max(0, cfg.min_barge_in_ms - snap.acoustic.speech_duration_ms)

        clarification: ClarificationMode = "none"
        if decision.kind is DirectiveKind.CLARIFY_AUDIO:
            clarification = "audio"
        elif decision.kind is DirectiveKind.CLARIFY_MEANING:
            clarification = "meaning"

        return LiveKitTurnAction(
            decision=decision,
            kind=decision.kind,
            should_commit=decision.kind is DirectiveKind.COMMIT_USER_TURN,
            should_interrupt=decision.kind is DirectiveKind.YIELD_ASSISTANT,
            should_ignore=decision.kind is DirectiveKind.IGNORE_USER_TURN,
            clarification_mode=clarification,
            should_nudge=decision.kind is DirectiveKind.NUDGE_USER,
            suggested_wait_ms=suggested_wait_ms,
            reason=decision.reason,
        )
