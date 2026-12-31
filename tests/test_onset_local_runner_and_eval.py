"""Offline unit tests for local causal Onset Gate runner, prompt formatting, and eval helpers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from onset_heldout_eval import replay_onset_gate_stream
from onset_mlx_gate import (
    compute_binary_metrics,
    evaluate_hysteresis_chatter,
    load_onset_jsonl,
)

from turnpilot import (
    CausalOnsetRunner,
    HysteresisConfig,
    OnsetMarkerProbabilities,
    OnsetWindowSlice,
    TurnRef,
    format_onset_window_prompt,
    marker_logits_to_probabilities,
    normalize_onset_text,
)
from turnpilot.acoustic_eval import AcousticPoint, replay_acoustic_endpoints


def test_normalize_onset_text_collapses_cjk_spaces_only() -> None:
    assert normalize_onset_text("您 好 我 姓 沛") == "您好我姓沛"
    assert normalize_onset_text("OK 我 已经 merge PR 了。") == "OK 我已经 merge PR 了。"
    assert (
        normalize_onset_text("明 天 天 气 怎 么 样 ？", strip_terminal_punctuation=True)
        == "明天天气怎么样"
    )


def test_format_onset_window_prompt_is_shift_invariant_and_validates() -> None:
    w1 = [
        OnsetWindowSlice(160, 1, "我 想 查", pause_ms=0, speech_active=True),
        OnsetWindowSlice(320, 2, "我 想 查 天 气。", pause_ms=320, speech_active=False),
    ]
    w2 = [
        OnsetWindowSlice(15160, 1, "我 想 查", pause_ms=0, speech_active=True),
        OnsetWindowSlice(15320, 2, "我 想 查 天 气。", pause_ms=320, speech_active=False),
    ]
    p1 = format_onset_window_prompt(w1, strip_terminal_punctuation=True)
    p2 = format_onset_window_prompt(w2, strip_terminal_punctuation=True)
    assert p1 == p2
    assert "[+0ms rev=1 speech] 我想查\n[+160ms rev=2 pause=320ms] 我想查天气\n->" == p1

    with pytest.raises(ValueError, match="between 1 and 8"):
        format_onset_window_prompt([])
    with pytest.raises(ValueError, match="non-decreasing"):
        format_onset_window_prompt(
            [
                OnsetWindowSlice(300, 1, "a", pause_ms=0),
                OnsetWindowSlice(200, 2, "b", pause_ms=0),
            ]
        )


def test_marker_logits_to_probabilities_and_causal_runner() -> None:
    probs = marker_logits_to_probabilities([0.0, 2.0, -2.0, -4.0], latency_ms=21.5)
    assert probs.complete_probability == pytest.approx(0.5)
    assert probs.clarification_probability > 0.85
    assert probs.backchannel_probability < 0.15
    assert probs.ignore_probability < 0.05
    assert probs.latency_ms == 21.5

    with pytest.raises(ValueError, match="4 marker logits"):
        marker_logits_to_probabilities([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="finite"):
        marker_logits_to_probabilities([0.1, float("nan"), 0.0, 0.0])

    class _FakeScorer:
        def __init__(self) -> None:
            self.seen_lens: list[int] = []

        def score_window(self, window: Sequence[OnsetWindowSlice]) -> OnsetMarkerProbabilities:
            self.seen_lens.append(len(window))
            text = window[-1].text
            p = 0.85 if text.endswith("天气") else 0.35
            return OnsetMarkerProbabilities(complete_probability=p, model="fake")

    scorer = _FakeScorer()
    runner = CausalOnsetRunner(scorer, HysteresisConfig(0.40, 0.30, max_window_frames=4))
    ref = TurnRef("s", "t1", 0)
    o1 = runner.observe_slice(
        ref, OnsetWindowSlice(100, 1, "帮我查", pause_ms=0, speech_active=True)
    )
    o2 = runner.observe_slice(
        ref, OnsetWindowSlice(260, 2, "帮我查天气", pause_ms=240, speech_active=False)
    )
    o3 = runner.observe_slice(
        ref, OnsetWindowSlice(420, 2, "帮我查天气呀", pause_ms=400, speech_active=False)
    )
    assert scorer.seen_lens == [1, 2, 3]
    assert o1.fired is False
    assert o2.fired is True and o2.active is True
    assert o3.fired is False and o3.active is True and o3.reason == "hysteresis_latched"
    runner.reset()
    assert runner.gate.active is False


def test_onset_mlx_pure_helpers_and_hysteresis_chatter(tmp_path: Path) -> None:
    jsonl = tmp_path / "sample.jsonl"
    rows = [
        {
            "turn_id": "t1",
            "speaker_id": "spk1",
            "scenario": "continuation_pause",
            "sample_weight": 1.0,
            "frames": [
                {
                    "timestamp_ms": 160,
                    "transcript_revision": 1,
                    "text": "我想查",
                    "pause_ms": 0,
                    "speech_active": True,
                },
                {
                    "timestamp_ms": 320,
                    "transcript_revision": 1,
                    "text": "我想查",
                    "pause_ms": 190,
                    "speech_active": False,
                },
            ],
            "labels": {"commit": 0, "clarify": 0, "backchannel": 0, "ignore": 0},
        },
        {
            "turn_id": "t1",
            "speaker_id": "spk1",
            "scenario": "turn_complete",
            "sample_weight": 2.5,
            "frames": [
                {
                    "timestamp_ms": 160,
                    "transcript_revision": 1,
                    "text": "我想查",
                    "pause_ms": 0,
                    "speech_active": True,
                },
                {
                    "timestamp_ms": 480,
                    "transcript_revision": 2,
                    "text": "我想查天气。",
                    "pause_ms": 360,
                    "speech_active": False,
                },
            ],
            "labels": {"commit": 1, "clarify": 0, "backchannel": 0, "ignore": 0},
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    loaded = load_onset_jsonl(jsonl, strip_terminal_punctuation=True)
    assert len(loaded) == 2
    assert loaded[1].prompt.endswith("我想查天气\n->")

    metrics = compute_binary_metrics([0.1, 0.9, 0.45, 0.2], [0, 1, 0, 1], threshold=0.40)
    assert metrics["tp"] == 1 and metrics["fp"] == 1 and metrics["fn"] == 1 and metrics["tn"] == 1
    assert metrics["roc_auc"] == pytest.approx(0.75)

    chatter = evaluate_hysteresis_chatter(
        {
            "osc": [
                (OnsetWindowSlice(100, 1, "a", pause_ms=200), 0.42, 0),
                (OnsetWindowSlice(200, 1, "a", pause_ms=300), 0.35, 0),
                (OnsetWindowSlice(300, 1, "a", pause_ms=400), 0.44, 1),
            ]
        }
    )
    assert chatter["naive_total_fires"] == 2
    assert chatter["hysteresis_total_fires"] == 1


def test_replay_onset_gate_stream_holds_continuation_and_commits_complete_early() -> None:
    # 5 frames speech (0..160ms), then 704ms hesitation pause (192..864ms),
    # resumed speech (896..1024ms), then final complete pause (1056..1696ms)
    frames: list[AcousticPoint] = []
    for t in range(32, 160 + 1, 32):
        frames.append(AcousticPoint(t, 0.95, -20.0))
    for t in range(192, 864 + 1, 32):
        frames.append(AcousticPoint(t, 0.05, -55.0))
    for t in range(896, 1024 + 1, 32):
        frames.append(AcousticPoint(t, 0.95, -20.0))
    for t in range(1056, 1792 + 1, 32):
        frames.append(AcousticPoint(t, 0.05, -55.0))

    asr_updates = {
        96: (1, "因 为 我", False),
        960: (2, "因 为 我 想 查 天 气", False),
    }

    class _KeywordScorer:
        def score_window(self, window: Sequence[OnsetWindowSlice]) -> OnsetMarkerProbabilities:
            txt = normalize_onset_text(window[-1].text)
            if "天气" in txt:
                return OnsetMarkerProbabilities(complete_probability=0.88, model="kw")
            return OnsetMarkerProbabilities(complete_probability=0.12, model="kw")

    fixed_trace = replay_acoustic_endpoints(frames, pause_deadline_ms=640)
    onset_trace, stats = replay_onset_gate_stream(
        frames,
        asr_updates,
        _KeywordScorer(),
        semantic_commit_probability=0.40,
        min_pause_ms=192,
        score_pause_ms=192,
        max_pause_ms=1200,
    )
    balanced_trace, _ = replay_onset_gate_stream(frames, asr_updates, _KeywordScorer())

    # Fixed 640ms falsely cuts off inside the 704ms hesitation pause (at 800ms),
    # then fires again at 1664ms.
    assert len(fixed_trace.endpoint_times_ms) == 2
    assert fixed_trace.endpoint_times_ms[0] == 800
    # Onset Gate holds through the 704ms hesitation pause and fires ONCE early
    # at 1216ms (fast 192ms profile) or 1504ms (balanced 480ms profile, vs 1664ms fixed).
    assert len(onset_trace.endpoint_times_ms) == 1
    assert onset_trace.endpoint_times_ms[0] == 1216
    assert len(balanced_trace.endpoint_times_ms) == 1
    assert balanced_trace.endpoint_times_ms[0] == 1504
    assert stats["score_calls"] >= 2


def test_turn_suffix_isolation_drops_committed_prefix() -> None:
    from onset_heldout_eval import _turn_suffix_text

    assert _turn_suffix_text("您 好 我 姓 沛 我 想 查 天 气", "您 好 我 姓 沛") == "我 想 查 天 气"
    assert _turn_suffix_text("您 好 我们 想 买", "您 好 我") == "我们 想 买"
