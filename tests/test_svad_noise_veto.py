"""Tests for bounded 200ms async SVAD noise-veto channel and explicit clear_transcript semantics."""

from __future__ import annotations

from turnpilot import (
    AcousticSignal,
    AudioQuality,
    DirectiveKind,
    HostState,
    NoiseVetoSignal,
    PolicyConfig,
    TranscriptSignal,
    TurnPolicy,
    TurnRef,
)
from turnpilot.action_gate import ProvisionalActionGate


def test_svad_veto_arriving_first_immediately_ignores_and_clears_transcript() -> None:
    ref = TurnRef("sess-1", "turn-1", 0)
    policy = TurnPolicy(PolicyConfig(noise_veto_wait_ms=200, require_noise_veto_wait=True))
    decision = policy.decide(
        HostState(ref, now_ms=1000, session_active=True),
        AcousticSignal(
            ref,
            observed_at_ms=1000,
            speech_active=False,
            pause_duration_ms=300,
            audio_quality=AudioQuality.CLEAR,
        ),
        TranscriptSignal(ref, available_at_ms=950, revision=1, text="电视新闻播报", is_final=True),
        noise_veto=NoiseVetoSignal(
            ref, received_at_ms=900, is_background_noise=True, confidence=0.95
        ),
    )
    assert decision.kind is DirectiveKind.IGNORE_USER_TURN
    assert decision.reason == "svad_background_noise_veto"
    assert decision.clear_transcript is True


def test_svad_bounded_200ms_wait_then_timeout_releases_normal_speech() -> None:
    ref = TurnRef("sess-1", "turn-2", 0)
    policy = TurnPolicy(PolicyConfig(noise_veto_wait_ms=200, require_noise_veto_wait=True))
    transcript = TranscriptSignal(
        ref, available_at_ms=1000, revision=1, text="帮我规划散步路线", is_final=True
    )

    # At +150ms (< 200ms cap) with no SVAD verdict yet -> WAIT
    d_wait = policy.decide(
        HostState(ref, now_ms=1150, session_active=True),
        AcousticSignal(
            ref,
            observed_at_ms=1150,
            speech_active=False,
            pause_duration_ms=700,
            audio_quality=AudioQuality.CLEAR,
        ),
        transcript,
    )
    assert d_wait.kind is DirectiveKind.WAIT
    assert d_wait.reason == "await_svad_noise_veto"
    assert d_wait.clear_transcript is False

    # At +200ms (reached 200ms cap) -> release normal speech without blocking
    d_release = policy.decide(
        HostState(ref, now_ms=1200, session_active=True),
        AcousticSignal(
            ref,
            observed_at_ms=1200,
            speech_active=False,
            pause_duration_ms=750,
            audio_quality=AudioQuality.CLEAR,
        ),
        transcript,
    )
    assert d_release.kind is DirectiveKind.COMMIT_USER_TURN
    assert d_release.clear_transcript is False


def test_svad_non_noise_verdict_releases_immediately_before_200ms() -> None:
    ref = TurnRef("sess-1", "turn-3", 0)
    policy = TurnPolicy(PolicyConfig(noise_veto_wait_ms=200, require_noise_veto_wait=True))
    decision = policy.decide(
        HostState(ref, now_ms=1050, session_active=True),
        AcousticSignal(
            ref,
            observed_at_ms=1050,
            speech_active=False,
            pause_duration_ms=700,
            audio_quality=AudioQuality.CLEAR,
        ),
        TranscriptSignal(
            ref, available_at_ms=1000, revision=1, text="缩短到三点五公里", is_final=True
        ),
        noise_veto=NoiseVetoSignal(
            ref, received_at_ms=1040, is_background_noise=False, confidence=0.92
        ),
    )
    assert decision.kind is DirectiveKind.COMMIT_USER_TURN
    assert decision.clear_transcript is False


def test_action_gate_emits_svad_veto_immediately_before_max_pause() -> None:
    ref = TurnRef("sess-1", "turn-4", 0)
    gate = ProvisionalActionGate(TurnPolicy(PolicyConfig(noise_veto_wait_ms=200)))
    host = HostState(ref, now_ms=1000, session_active=True)
    acoustic = AcousticSignal(
        ref,
        observed_at_ms=1000,
        speech_active=False,
        pause_duration_ms=250,
        audio_quality=AudioQuality.CLEAR,
    )
    assert gate.arm(host, acoustic) is True

    decision = gate.decide(
        host,
        acoustic,
        TranscriptSignal(ref, available_at_ms=960, revision=1, text="背景电视声音", is_final=True),
        noise_veto=NoiseVetoSignal(ref, received_at_ms=990, is_background_noise=True),
        await_noise_veto=True,
    )
    assert decision.kind is DirectiveKind.IGNORE_USER_TURN
    assert decision.clear_transcript is True
