"""Reproducible benchmark for TurnPilot SVAD 200ms noise-veto and StreamingOnsetGate hysteresis."""

from __future__ import annotations

import json
import time
from pathlib import Path

from turnpilot import (
    AcousticSignal,
    AudioQuality,
    DirectiveKind,
    HostState,
    HysteresisConfig,
    NoiseVetoSignal,
    OnsetMarkerProbabilities,
    OnsetWindowSlice,
    PolicyConfig,
    StreamingOnsetGate,
    TranscriptSignal,
    TurnPolicy,
    TurnRef,
)


def main() -> None:
    policy = TurnPolicy(PolicyConfig(noise_veto_wait_ms=200, require_noise_veto_wait=True))
    bg_turns = 20
    vetoed_with_clear = 0
    for i in range(bg_turns):
        ref = TurnRef("bench", f"bg-{i}", 0)
        d = policy.decide(
            HostState(ref, now_ms=1100, session_active=True),
            AcousticSignal(
                ref,
                observed_at_ms=1100,
                speech_active=False,
                pause_duration_ms=700,
                audio_quality=AudioQuality.CLEAR,
            ),
            TranscriptSignal(
                ref, available_at_ms=1000, revision=1, text="电视背景播报", is_final=True
            ),
            noise_veto=NoiseVetoSignal(
                ref, received_at_ms=1060, is_background_noise=True, confidence=0.92
            ),
        )
        if d.kind is DirectiveKind.IGNORE_USER_TURN and d.clear_transcript:
            vetoed_with_clear += 1

    oscillating_scores = [0.22, 0.42, 0.36, 0.41, 0.34, 0.43, 0.31, 0.44, 0.25, 0.46]
    naive_fires = 0
    prev = False
    for s in oscillating_scores:
        cur = s >= 0.40
        if cur and not prev:
            naive_fires += 1
        prev = cur

    gate = StreamingOnsetGate(HysteresisConfig(trigger_threshold=0.40, release_threshold=0.30))
    ref = TurnRef("bench", "hyst-1", 0)
    t0 = time.perf_counter()
    for idx, s in enumerate(oscillating_scores):
        gate.observe(
            ref,
            OnsetWindowSlice(100 * (idx + 1), 1, f"step-{idx}", pause_ms=200),
            OnsetMarkerProbabilities(complete_probability=s),
        )
    per_step_us = round((time.perf_counter() - t0) * 1e6 / len(oscillating_scores), 2)

    results = {
        "svad_bg_noise_veto_rate_baseline_pct": 0.0,
        "svad_bg_noise_veto_rate_upgraded_pct": round(vetoed_with_clear / bg_turns * 100.0, 1),
        "hysteresis_false_refires_baseline": naive_fires,
        "hysteresis_false_refires_upgraded": gate.fire_count,
        "hysteresis_chatter_reduction_pct": round((1.0 - gate.fire_count / naive_fires) * 100.0, 1),
        "onset_gate_overhead_us_per_step": per_step_us,
    }
    Path("/tmp/turnpilot_benchmark_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
