"""Tests for StreamingOnsetGate rolling 1-4 frame window and hysteresis debouncing."""

from __future__ import annotations

from turnpilot import (
    HysteresisConfig,
    OnsetMarkerProbabilities,
    OnsetWindowSlice,
    StreamingOnsetGate,
    TurnRef,
)


def test_onset_gate_hysteresis_prevents_boundary_chatter() -> None:
    ref = TurnRef("sess-1", "turn-1", 0)
    gate = StreamingOnsetGate(HysteresisConfig(trigger_threshold=0.40, release_threshold=0.30))

    # Below 0.40 -> no fire
    o1 = gate.observe(
        ref,
        OnsetWindowSlice(100, 1, "帮我看看", pause_ms=120),
        OnsetMarkerProbabilities(complete_probability=0.35),
    )
    assert o1.fired is False and o1.active is False and o1.window_size == 1

    # Crosses >= 0.40 -> fires once
    o2 = gate.observe(
        ref,
        OnsetWindowSlice(200, 1, "帮我看看天气", pause_ms=260),
        OnsetMarkerProbabilities(complete_probability=0.45, ignore_probability=0.05),
    )
    assert o2.fired is True and o2.active is True and o2.window_size == 2
    assert o2.signal.complete_probability == 0.45
    assert o2.signal.response_probability == 0.95

    # Oscillates in deadband [0.30, 0.40) -> stays latched, does NOT re-fire
    o3 = gate.observe(
        ref,
        OnsetWindowSlice(300, 1, "帮我看看天气", pause_ms=340),
        OnsetMarkerProbabilities(complete_probability=0.34),
    )
    assert o3.fired is False and o3.active is True and o3.reason == "hysteresis_latched"

    # Drops < 0.30 -> releases
    o4 = gate.observe(
        ref,
        OnsetWindowSlice(400, 2, "帮我看看天气还有", pause_ms=0, speech_active=True),
        OnsetMarkerProbabilities(complete_probability=0.22),
    )
    assert o4.fired is False and o4.active is False and o4.reason == "hysteresis_released"
    assert gate.fire_count == 1


def test_onset_gate_caps_rolling_window_at_four_and_resets_on_new_turn() -> None:
    gate = StreamingOnsetGate(HysteresisConfig(max_window_frames=4))
    ref1 = TurnRef("sess-1", "turn-1", 0)
    for i in range(6):
        out = gate.observe(
            ref1,
            OnsetWindowSlice(100 * (i + 1), 1, f"chunk-{i}", pause_ms=50),
            OnsetMarkerProbabilities(complete_probability=0.2),
        )
    assert out.window_size == 4
    assert [s.timestamp_ms for s in gate.window] == [300, 400, 500, 600]

    ref2 = TurnRef("sess-1", "turn-2", 0)
    out2 = gate.observe(
        ref2,
        OnsetWindowSlice(700, 1, "新一轮", pause_ms=100),
        OnsetMarkerProbabilities(complete_probability=0.5),
    )
    assert out2.window_size == 1 and out2.fired is True
