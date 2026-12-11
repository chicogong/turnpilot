"""Tests for zero-dependency host adapters (TurnBridge, Pipecat, LiveKit)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from turnpilot import AudioQuality, DirectiveKind, PolicyConfig, TurnPolicy, TurnRef
from turnpilot.action_gate import ProvisionalActionGate
from turnpilot.adapters import LiveKitTurnAdapter, PipecatTurnAdapter, TurnBridge


@dataclass(frozen=True)
class UserStartedSpeakingFrame:
    pass


@dataclass(frozen=True)
class UserStoppedSpeakingFrame:
    pass


@dataclass(frozen=True)
class InterimTranscriptionFrame:
    text: str


@dataclass(frozen=True)
class TranscriptionFrame:
    text: str


@dataclass(frozen=True)
class BotStartedSpeakingFrame:
    pass


@dataclass(frozen=True)
class BotStoppedSpeakingFrame:
    asked_question: bool = False


def test_turn_bridge_requires_begin_turn() -> None:
    bridge = TurnBridge()
    with pytest.raises(RuntimeError, match="begin_turn"):
        bridge.evaluate(now_ms=100)


def test_turn_bridge_causal_commit_and_stale_revision_rejection() -> None:
    bridge = TurnBridge(TurnPolicy(PolicyConfig()))
    ref = TurnRef(session_id="s1", turn_id="t1", generation=0)
    bridge.begin_turn(ref, now_ms=0)

    bridge.on_vad(100, speech_active=True, audio_quality=AudioQuality.CLEAR)
    assert bridge.evaluate(200).kind is DirectiveKind.WAIT

    t1 = bridge.on_transcript(250, "hello", is_final=False, revision=2)
    assert t1 is not None and t1.revision == 2
    # Stale revision 1 must be ignored.
    assert bridge.on_transcript(260, "old", is_final=False, revision=1) is None

    # Stop speaking at t=400, final transcript arrives at t=500, semantic complete at t=620.
    bridge.on_vad(400, speech_active=False, audio_quality=AudioQuality.CLEAR)
    t2 = bridge.on_transcript(500, "hello there", is_final=True, revision=3)
    assert t2 is not None and t2.revision == 3

    # Refresh acoustic heartbeat at 600ms (pause = 200ms >= min_pause_ms 192ms).
    bridge.on_vad(600, speech_active=False, audio_quality=AudioQuality.CLEAR)
    bridge.on_semantic(620, complete_probability=0.95, transcript_revision=3, model="test-sem")

    snap = bridge.snapshot(620)
    assert snap.is_current
    assert snap.decision.kind is DirectiveKind.COMMIT_USER_TURN
    assert snap.decision.used_semantic is True


def test_turn_bridge_semantic_hold_until_max_pause() -> None:
    bridge = TurnBridge(TurnPolicy(PolicyConfig()))
    bridge.begin_turn(TurnRef("s1", "t2", 0), now_ms=0)

    bridge.on_vad(100, speech_active=True, audio_quality=AudioQuality.CLEAR)
    bridge.on_vad(400, speech_active=False, audio_quality=AudioQuality.CLEAR)
    bridge.on_transcript(500, "I was thinking about...", is_final=True, revision=1)
    bridge.on_semantic(650, complete_probability=0.05, transcript_revision=1, model="test-sem")

    # At 700ms (pause=300ms), semantic hold keeps waiting.
    bridge.on_vad(700, speech_active=False)
    assert bridge.evaluate(700).kind is DirectiveKind.WAIT

    # At 1650ms (pause=1250ms >= max_pause_ms=1200ms), hard cap commits turn.
    bridge.on_vad(1650, speech_active=False)
    decision = bridge.evaluate(1650)
    assert decision.kind is DirectiveKind.COMMIT_USER_TURN
    assert decision.reason == "max_pause"


def test_turn_bridge_with_provisional_action_gate() -> None:
    gate = ProvisionalActionGate(TurnPolicy(PolicyConfig()))
    bridge = TurnBridge(gate=gate)
    bridge.begin_turn(TurnRef("s1", "t3", 0), now_ms=0)

    bridge.on_vad(100, speech_active=True, audio_quality=AudioQuality.CLEAR)
    bridge.on_vad(400, speech_active=False, audio_quality=AudioQuality.CLEAR)
    bridge.on_transcript(500, "book a flight", is_final=False, revision=1)
    bridge.on_semantic(620, complete_probability=0.95, transcript_revision=1, model="test-sem")

    # Partial transcript without stable_partial_ms must wait under ProvisionalActionGate.
    bridge.on_vad(620, speech_active=False)
    assert bridge.evaluate(620).kind is DirectiveKind.WAIT

    # Once final transcript + aligned semantic arrive, gate releases early.
    bridge.on_transcript(700, "book a flight to Tokyo", is_final=True, revision=2)
    bridge.on_semantic(720, complete_probability=0.96, transcript_revision=2, model="test-sem")
    bridge.on_vad(720, speech_active=False)
    assert bridge.evaluate(720).kind is DirectiveKind.COMMIT_USER_TURN


def test_pipecat_adapter_frames_barge_in_and_backchannel() -> None:
    adapter = PipecatTurnAdapter()
    adapter.begin_turn(TurnRef("pipecat-1", "turn-1", 0), now_ms=0)

    # Bot starts speaking.
    act = adapter.on_frame(BotStartedSpeakingFrame(), now_ms=100)
    assert act.kind is DirectiveKind.NO_ACTION

    # Echo during bot speech must NOT interrupt.
    act = adapter.on_frame(UserStartedSpeakingFrame(), now_ms=200, echo_likely=True)
    assert not act.emit_interruption
    assert act.kind is DirectiveKind.NO_ACTION

    # Switch to new turn for clean near-end speech while bot is speaking.
    adapter.begin_turn(TurnRef("pipecat-1", "turn-2", 0), now_ms=500)
    adapter.on_frame(BotStartedSpeakingFrame(), now_ms=500)
    adapter.on_frame(UserStartedSpeakingFrame(), now_ms=600, echo_likely=False)

    # Short overlap (100ms < 320ms) waits.
    act = adapter.tick(now_ms=700, speech_active=True)
    assert act.kind is DirectiveKind.WAIT
    assert not act.emit_interruption

    # Backchannel semantic signal suppresses interruption.
    adapter.on_frame(InterimTranscriptionFrame(text="uh-huh"), now_ms=940)
    act = adapter.tick(now_ms=950, speech_active=True)
    act = adapter.on_semantic(
        now_ms=950,
        complete_probability=0.5,
        backchannel_probability=0.92,
        model="bc-judge",
    )
    assert act.kind is DirectiveKind.NO_ACTION
    assert act.reason == "backchannel"
    assert not act.emit_interruption

    # Sustained near-end speech without backchannel triggers interruption.
    adapter.begin_turn(TurnRef("pipecat-1", "turn-3", 0), now_ms=1000)
    adapter.on_frame(BotStartedSpeakingFrame(), now_ms=1000)
    adapter.on_frame(UserStartedSpeakingFrame(), now_ms=1000)
    act = adapter.tick(now_ms=1400, speech_active=True)
    assert act.emit_interruption is True
    assert act.kind is DirectiveKind.YIELD_ASSISTANT


def test_pipecat_adapter_clarify_audio_on_poor_quality() -> None:
    adapter = PipecatTurnAdapter()
    adapter.begin_turn(TurnRef("pipecat-1", "turn-4", 0), now_ms=0)

    adapter.on_frame(UserStartedSpeakingFrame(), now_ms=100, audio_quality=AudioQuality.POOR)
    adapter.on_frame(UserStoppedSpeakingFrame(), now_ms=500, audio_quality=AudioQuality.POOR)
    adapter.on_frame(TranscriptionFrame(text="mumble"), now_ms=600)

    # At 1200ms (pause=700ms >= baseline 640ms), poor audio routes to CLARIFY_AUDIO.
    act = adapter.tick(now_ms=1200, speech_active=False, audio_quality=AudioQuality.POOR)
    assert act.kind is DirectiveKind.CLARIFY_AUDIO
    assert act.clarification_mode == "audio"
    assert not act.emit_user_turn_commit


def test_livekit_adapter_wait_hint_ignore_and_nudge() -> None:
    adapter = LiveKitTurnAdapter()
    adapter.begin_turn(TurnRef("lk-room", "t-1", 0), now_ms=0)

    # Normal turn with suggested_wait_ms hints.
    adapter.on_user_speech_started(now_ms=100, audio_quality=AudioQuality.CLEAR)
    adapter.on_user_speech_stopped(now_ms=400, audio_quality=AudioQuality.CLEAR)
    act = adapter.poll(now_ms=500, speech_active=False)
    assert act.kind is DirectiveKind.WAIT
    assert act.suggested_wait_ms == 92  # min_pause_ms (192) - pause (100)

    # Unaddressed speech -> IGNORE_USER_TURN.
    adapter.on_final_transcript("hey honey pass the salt", now_ms=600)
    adapter.poll(now_ms=650, speech_active=False)
    act = adapter.on_semantic_score(
        now_ms=650,
        complete_probability=0.92,
        response_probability=0.03,
        model="addr-judge",
    )
    assert act.kind is DirectiveKind.IGNORE_USER_TURN
    assert act.should_ignore is True
    assert not act.should_commit

    # Idle after assistant question -> NUDGE_USER.
    adapter.begin_turn(TurnRef("lk-room", "t-2", 0), now_ms=1000)
    adapter.on_agent_state_changed("speaking", now_ms=1000)
    adapter.on_agent_state_changed(
        "listening",
        now_ms=2000,
        asked_question=True,
        allow_nudge=True,
    )
    act = adapter.poll(now_ms=12500, speech_active=False)
    assert act.kind is DirectiveKind.NUDGE_USER
    assert act.should_nudge is True
