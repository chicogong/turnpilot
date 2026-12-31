"""Reproducible held-out comparison evaluation for TurnPilot Local Streaming Onset Gate.

Compares on the same causal acoustic and ASR streams:
  1. Fixed Silero 640 ms baseline
  2. AdaptiveSpeechGate 640 ms baseline
  3. Local Smart Turn v3.2 CPU (hybrid / bounded audio EOT)
  4. Direct Final ASR (Vosk)
  5. StreamingOnsetGate (0.40/0.30) + local MLX 0.5B LoRA marker gate

Tracks (all strictly outside training data and never vendored in Git):
  - adp-test: speaker-disjoint 1-4 frame Onset windows from adp export-onset
  - easyturn-real: untouched ASLP-lab/Easy-Turn-Testset real split (text + real audio)
  - eot-bench-zh: untouched livekit/eot-bench-data zh validation (344 turns)
  - smoothconv: untouched qualialabsAI/SmoothConv 2-ch recordings (CC BY-NC 4.0)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
import time
import wave
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from bounded_audio_replay import replay_bounded_audio_endpoints
from eot_bench_zh_replay import (
    ArmCounts,
    _percentile,
    add_evaluable_outcome,
    add_paired_evaluable,
    add_span_outcome,
    eligible_spans,
    endpoint_in_span,
)
from onset_mlx_gate import (
    MlxOnsetScorer,
    benchmark_checkpoint,
    compute_binary_metrics,
)
from smartturn_audio_adapter import LocalSmartTurnScorer, replay_hybrid_endpoints
from smoothconv_annotation_probe import labeled_windows, read_segments

from turnpilot.acoustic import AcousticFrame, AdaptiveGateConfig, AdaptiveSpeechGate
from turnpilot.acoustic_eval import (
    AcousticEndpointTrace,
    AcousticPoint,
    replay_acoustic_endpoints,
    summarize_endpoint_alignment,
)
from turnpilot.file_adapters import SileroOnnxVad
from turnpilot.models import (
    AudioQuality,
    DirectiveKind,
    HostState,
    TranscriptSignal,
    TurnRef,
)
from turnpilot.onset_gate import (
    HysteresisConfig,
    OnsetMarkerProbabilities,
    OnsetMarkerScorer,
    OnsetWindowSlice,
    StreamingOnsetGate,
)
from turnpilot.policy import PolicyConfig, TurnPolicy

_TERMINAL_COMMIT = {
    DirectiveKind.COMMIT_USER_TURN,
    DirectiveKind.CLARIFY_AUDIO,
    DirectiveKind.CLARIFY_MEANING,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_pcm16_16k(wav_path: Path, scratch_dir: Path, stem: str) -> bytes:
    with wave.open(str(wav_path), "rb") as source:
        params = (
            source.getframerate(),
            source.getnchannels(),
            source.getsampwidth(),
            source.getcomptype(),
        )
        if params == (16000, 1, 2, "NONE"):
            return wav_path.read_bytes()
    out_wav = scratch_dir / f"{stem}_16k.wav"
    subprocess.run(
        [
            "sox",
            "-D",
            str(wav_path),
            "-r",
            "16000",
            "-c",
            "1",
            "-b",
            "16",
            "-e",
            "signed-integer",
            str(out_wav),
        ],
        check=True,
        capture_output=True,
    )
    return out_wav.read_bytes()


def _turn_suffix_text(full_hyp: str, committed_hyp: str) -> str:
    """Return only ASR tokens produced after the previous turn's committed prefix."""
    if not committed_hyp:
        return full_hyp.strip()
    committed_words = committed_hyp.split()
    full_words = full_hyp.split()
    match_len = 0
    for cw, fw in zip(committed_words, full_words, strict=False):
        if cw != fw:
            break
        match_len += 1
    return " ".join(full_words[match_len:]).strip()


def replay_onset_gate_stream(
    frames: list[AcousticPoint],
    asr_updates_by_ms: dict[int, tuple[int, str, bool]],
    scorer: OnsetMarkerScorer,
    *,
    trigger_threshold: float = 0.40,
    release_threshold: float = 0.30,
    semantic_commit_probability: float = 0.80,
    min_pause_ms: int = 480,
    score_pause_ms: int = 224,
    step_ms: int = 160,
    baseline_pause_ms: int = 640,
    max_pause_ms: int = 960,
    gate_config: AdaptiveGateConfig | None = None,
    model_ready_delay_ms: float | None = None,
) -> tuple[AcousticEndpointTrace, dict[str, Any]]:
    """Run causal Silero + ASR observations through StreamingOnsetGate + TurnPolicy.

    Does NOT access future frames or labels. Isolates per-turn ASR text across
    turn boundaries, issues at most one in-flight model forward per ``step_ms``
    (or new ASR revision) once ``pause_duration_ms >= score_pause_ms``, advances
    result availability by actual inference latency (or ``model_ready_delay_ms``)
    rounded up to the next observed frame, discards stale in-flight results when
    speech resumes / ASR revises / turn commits, and delegates final deadline
    arbitration to ``TurnPolicy``.
    """
    if model_ready_delay_ms is not None and model_ready_delay_ms < 0:
        raise ValueError("model_ready_delay_ms must be non-negative")

    vad_gate = AdaptiveSpeechGate(gate_config)
    onset_gate = StreamingOnsetGate(
        HysteresisConfig(trigger_threshold=trigger_threshold, release_threshold=release_threshold)
    )
    policy = TurnPolicy(
        PolicyConfig(
            min_pause_ms=min_pause_ms,
            baseline_pause_ms=baseline_pause_ms,
            max_pause_ms=max_pause_ms,
            semantic_commit_probability=semantic_commit_probability,
            semantic_hold_probability=release_threshold,
        )
    )

    generation = 0
    ref = TurnRef("eval-stream", "channel", generation)
    transcript: TranscriptSignal | None = None
    last_raw_hyp = ""
    committed_raw_hyp = ""
    last_semantic = None
    last_speech_slice_ms = -step_ms
    last_pause_score_ms = -step_ms
    last_scored_rev = -1
    pending_score: tuple[float, int, OnsetWindowSlice, OnsetMarkerProbabilities] | None = None

    endpoints: list[int] = []
    active_frames: list[int] = []
    latencies_ms: list[float] = []
    score_calls = 0
    chatter_naive_fires = 0
    chatter_naive_prev = False
    hysteresis_fires = 0
    ignored_turns = 0
    stale_results_discarded = 0

    for point in frames:
        if point.observed_at_ms in asr_updates_by_ms:
            rev, raw_hyp, is_final = asr_updates_by_ms[point.observed_at_ms]
            last_raw_hyp = raw_hyp
            turn_text = _turn_suffix_text(raw_hyp, committed_raw_hyp)
            if turn_text:
                transcript = TranscriptSignal(ref, point.observed_at_ms, rev, turn_text, is_final)

        acoustic = vad_gate.observe(
            AcousticFrame(
                ref,
                point.observed_at_ms,
                point.speech_probability,
                point.energy_dbfs,
                audio_quality=AudioQuality.CLEAR,
            )
        )
        if acoustic.speech_active:
            active_frames.append(point.observed_at_ms)
            if pending_score is not None:
                pending_score = None
                stale_results_discarded += 1
            chatter_naive_prev = False
            last_pause_score_ms = -step_ms
            last_semantic = None
            if (
                transcript is not None
                and transcript.text.strip()
                and point.observed_at_ms - last_speech_slice_ms >= step_ms
            ):
                # Record active speech context into rolling 1-4 window without model inference
                slice_obs = OnsetWindowSlice(
                    timestamp_ms=point.observed_at_ms,
                    transcript_revision=transcript.revision,
                    text=transcript.text,
                    pause_ms=0,
                    speech_active=True,
                )
                onset_gate.observe(
                    ref,
                    slice_obs,
                    OnsetMarkerProbabilities(complete_probability=0.0, model="speech-context"),
                )
                last_speech_slice_ms = point.observed_at_ms
            continue

        pause_ms = acoustic.pause_duration_ms
        if pause_ms is None:
            if pending_score is not None:
                pending_score = None
                stale_results_discarded += 1
            continue

        rev_num = transcript.revision if transcript is not None else 0
        rev_text = transcript.text if transcript is not None else ""

        # 1. Deliver any in-flight inference whose causal completion time has arrived.
        matured_valid = False
        if pending_score is not None and point.observed_at_ms >= pending_score[0]:
            _, pending_gen, pending_slice, pending_probs = pending_score
            pending_score = None
            if (
                pending_gen != generation
                or transcript is None
                or pending_slice.transcript_revision != rev_num
            ):
                stale_results_discarded += 1
            else:
                naive_on = pending_probs.complete_probability >= trigger_threshold
                if naive_on and not chatter_naive_prev:
                    chatter_naive_fires += 1
                chatter_naive_prev = naive_on

                gate_out = onset_gate.observe(ref, pending_slice, pending_probs)
                if gate_out.fired:
                    hysteresis_fires += 1
                last_semantic = replace(gate_out.signal, received_at_ms=point.observed_at_ms)
                matured_valid = True

        # 2. Launch at most one in-flight local forward pass on pause cadence or new ASR revision.
        should_score = (
            not matured_valid
            and pending_score is None
            and pause_ms >= score_pause_ms
            and bool(rev_text.strip())
            and (point.observed_at_ms - last_pause_score_ms >= step_ms or rev_num > last_scored_rev)
        )
        if should_score:
            slice_obs = OnsetWindowSlice(
                timestamp_ms=point.observed_at_ms,
                transcript_revision=rev_num,
                text=rev_text,
                pause_ms=pause_ms,
                speech_active=False,
            )
            window_in = (*onset_gate.window[-3:], slice_obs) if onset_gate.window else (slice_obs,)
            probs = scorer.score_window(window_in)
            score_calls += 1
            latencies_ms.append(probs.latency_ms)
            last_pause_score_ms = point.observed_at_ms
            last_scored_rev = rev_num

            ready_delay_ms = (
                max(0.0, float(probs.latency_ms))
                if model_ready_delay_ms is None
                else float(model_ready_delay_ms)
            )
            ready_at_ms = point.observed_at_ms + ready_delay_ms
            if ready_at_ms <= point.observed_at_ms:
                naive_on = probs.complete_probability >= trigger_threshold
                if naive_on and not chatter_naive_prev:
                    chatter_naive_fires += 1
                chatter_naive_prev = naive_on

                gate_out = onset_gate.observe(ref, slice_obs, probs)
                if gate_out.fired:
                    hysteresis_fires += 1
                last_semantic = replace(gate_out.signal, received_at_ms=point.observed_at_ms)
            else:
                pending_score = (ready_at_ms, generation, slice_obs, probs)

        host = HostState(ref, now_ms=point.observed_at_ms, session_active=True)
        decision = policy.decide(host, acoustic, transcript, last_semantic)
        if decision.kind in _TERMINAL_COMMIT or decision.kind is DirectiveKind.IGNORE_USER_TURN:
            if decision.kind in _TERMINAL_COMMIT:
                endpoints.append(point.observed_at_ms)
            else:
                ignored_turns += 1
            if pending_score is not None:
                pending_score = None
                stale_results_discarded += 1
            generation += 1
            ref = TurnRef("eval-stream", "channel", generation)
            committed_raw_hyp = last_raw_hyp
            transcript = None
            last_semantic = None
            last_pause_score_ms = -step_ms
            last_speech_slice_ms = -step_ms
            chatter_naive_prev = False
            onset_gate.reset()

    if pending_score is not None:
        stale_results_discarded += 1

    stats = {
        "score_calls": score_calls,
        "latencies_ms": latencies_ms,
        "naive_fires": chatter_naive_fires,
        "hysteresis_fires": hysteresis_fires,
        "ignored_turns": ignored_turns,
        "stale_results_discarded": stale_results_discarded,
    }
    return AcousticEndpointTrace(tuple(endpoints), tuple(active_frames)), stats


def _decode_causal_vosk(
    wav_bytes: bytes, silero_model: Path, vosk_model: Any
) -> tuple[list[AcousticPoint], dict[int, tuple[int, str, bool]], int | None, Any]:
    """Extract causal 32ms Silero frames, Vosk ASR updates, and float32 waveform."""
    import numpy as np
    import vosk

    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        raw_pcm = source.readframes(source.getnframes())
    samples_i16 = np.frombuffer(raw_pcm, dtype="<i2")
    n_whole = (len(samples_i16) // 512) * 512
    samples_i16 = samples_i16[:n_whole]
    samples_f32 = samples_i16.astype(np.float32) / 32768.0

    vad = SileroOnnxVad(silero_model)
    rec = vosk.KaldiRecognizer(vosk_model, 16000)
    segments: list[str] = []
    last_hyp: tuple[str, bool] | None = None
    rev = 0
    first_final_ms: int | None = None
    asr_by_ms: dict[int, tuple[int, str, bool]] = {}
    frames: list[AcousticPoint] = []

    for offset in range(0, n_whole, 512):
        at_ms = (offset + 512) // 16
        chunk_i16 = samples_i16[offset : offset + 512]
        pcm = chunk_i16.tobytes()
        prob = vad.probability(pcm)
        chunk_f32 = samples_f32[offset : offset + 512]
        rms = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))
        energy_dbfs = 20.0 * math.log10(max(rms, 1e-6))
        frames.append(AcousticPoint(at_ms, prob, energy_dbfs))

        is_final = bool(rec.AcceptWaveform(pcm))
        parsed = json.loads(rec.Result() if is_final else rec.PartialResult())
        txt = str(parsed.get("text" if is_final else "partial") or "").strip()
        if is_final:
            if txt:
                segments.append(txt)
                if first_final_ms is None:
                    first_final_ms = at_ms
            else:
                continue
        elif not txt and segments:
            continue
        hyp = " ".join(segments + ([] if is_final else [txt])).strip()
        if (hyp, is_final) != last_hyp and hyp:
            last_hyp = (hyp, is_final)
            rev += 1
            asr_by_ms[at_ms] = (rev, hyp, is_final)

    return frames, asr_by_ms, first_final_ms, samples_f32


_WORKER_STATE: dict[str, Any] = {}


def _init_decode_worker(silero_path: str, vosk_dir: str, smartturn_path: str | None) -> None:
    import vosk

    vosk.SetLogLevel(-1)
    _WORKER_STATE["silero"] = Path(silero_path)
    _WORKER_STATE["vosk"] = vosk.Model(vosk_dir)
    _WORKER_STATE["smartturn"] = (
        LocalSmartTurnScorer(Path(smartturn_path)) if smartturn_path else None
    )


def _decode_eot_item(
    task: tuple[int, bytes],
) -> tuple[
    int,
    list[AcousticPoint],
    dict[int, tuple[int, str, bool]],
    int | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    list[float],
]:
    import soundfile as sf

    idx, audio_bytes = task
    samples_f32, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sr != 16000:
        raise ValueError(f"Expected 16kHz audio, got {sr}")
    with io.BytesIO() as buf:
        sf.write(buf, samples_f32, 16000, subtype="PCM_16", format="WAV")
        wav_bytes = buf.getvalue()

    frames, asr_by_ms, first_final_ms, whole_f32 = _decode_causal_vosk(
        wav_bytes, _WORKER_STATE["silero"], _WORKER_STATE["vosk"]
    )
    st_scorer = _WORKER_STATE.get("smartturn")
    st_hyb_eps = None
    st_bnd_eps = None
    st_times: list[float] = []
    if st_scorer is not None:
        st_hyb = replay_hybrid_endpoints(frames, whole_f32, st_scorer)
        st_bnd = replay_bounded_audio_endpoints(frames, whole_f32, st_scorer)
        st_hyb_eps = st_hyb.endpoint_times_ms
        st_bnd_eps = st_bnd.endpoint_times_ms
        st_times = [ev[2] for ev in st_hyb.score_events]
    return idx, frames, asr_by_ms, first_final_ms, st_hyb_eps, st_bnd_eps, st_times


def _decode_easyturn_item(
    task: tuple[int, str, str],
) -> tuple[
    int,
    str,
    list[AcousticPoint],
    dict[int, tuple[int, str, bool]],
    int | None,
    bool | None,
    bool | None,
]:
    idx, cat, wav_path_str = task
    wav_path = Path(wav_path_str)
    with tempfile.TemporaryDirectory(prefix="tp-et-item-") as tmp:
        wav_bytes = _ensure_pcm16_16k(wav_path, Path(tmp), f"et_{idx}")
    frames, asr_by_ms, first_final_ms, samples_f32 = _decode_causal_vosk(
        wav_bytes, _WORKER_STATE["silero"], _WORKER_STATE["vosk"]
    )
    st_scorer = _WORKER_STATE.get("smartturn")
    st_clip_0_8 = None
    st_hyb_fired = None
    if st_scorer is not None:
        st_clip_0_8 = st_scorer.score(samples_f32) >= 0.8
        st_hyb = replay_hybrid_endpoints(frames, samples_f32, st_scorer)
        st_hyb_fired = bool(st_hyb.endpoint_times_ms)
    return idx, cat, frames, asr_by_ms, first_final_ms, st_clip_0_8, st_hyb_fired


def evaluate_easyturn_real(
    easyturn_root: Path,
    scorer: MlxOnsetScorer,
    *,
    silero_model: Path | None = None,
    vosk_model_dir: Path | None = None,
    smartturn_model: Path | None = None,
    max_audio_per_category: int | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Evaluate untouched ASLP-lab/Easy-Turn-Testset real split (text + optional real audio)."""
    from easyturn_jev_probe import _load, _sample

    comp_list = easyturn_root / "testset/complete/complete_test.list"
    incomp_list = easyturn_root / "testset/incomplete/incomplete_real_test.list"
    bc_list = easyturn_root / "testset/backchannel/backchannel_test.list"
    wait_list = easyturn_root / "testset/wait/wait_test.list"

    comp_rows = [r for r in _load(comp_list, label="complete") if r["origin"] == "real"]
    incomp_rows = [r for r in _load(incomp_list, label="incomplete") if r["origin"] == "real"]
    bc_rows = [
        json.loads(line)
        for line in bc_list.read_text(encoding="utf-8").splitlines()
        if "_real" in json.loads(line)["extra"]["dataset"]
    ]
    wait_rows = [
        json.loads(line)
        for line in wait_list.read_text(encoding="utf-8").splitlines()
        if "_real" in json.loads(line)["extra"]["dataset"]
    ]

    # Exact 20+20 key-hash subset from docs/evaluation.md (selected_keys_sha256: 32d69183...)
    sample_40 = _sample(comp_rows + incomp_rows, 20, ("real",))
    sample_40_hash = hashlib.sha256("\n".join(r["key"] for r in sample_40).encode()).hexdigest()

    def score_text_rows(rows: list[tuple[str, str, int]], pause_ms: int = 320) -> dict[str, Any]:
        scores: list[float] = []
        targets: list[int] = []
        latencies: list[float] = []
        by_cat: dict[str, list[float]] = {}
        for cat, text, target in rows:
            s_obs = OnsetWindowSlice(
                timestamp_ms=pause_ms,
                transcript_revision=1,
                text=text,
                pause_ms=pause_ms,
                speech_active=False,
            )
            out = scorer.score_window((s_obs,))
            scores.append(out.complete_probability)
            targets.append(target)
            latencies.append(out.latency_ms)
            by_cat.setdefault(cat, []).append(out.complete_probability)
        metrics_0_40 = compute_binary_metrics(scores, targets, threshold=0.40)
        metrics_0_80 = compute_binary_metrics(scores, targets, threshold=0.80)
        lat_sorted = sorted(latencies)
        return {
            "metrics_at_0_40": metrics_0_40,
            "category_trigger_at_0_40": {
                cat: f"{sum(v >= 0.40 for v in vals)}/{len(vals)}"
                for cat, vals in sorted(by_cat.items())
            },
            "metrics_at_0_80": metrics_0_80,
            "category_trigger_at_0_80": {
                cat: f"{sum(v >= 0.80 for v in vals)}/{len(vals)}"
                for cat, vals in sorted(by_cat.items())
            },
            "latency_p50_ms": round(lat_sorted[len(lat_sorted) // 2], 2),
            "latency_p95_ms": round(lat_sorted[math.ceil(0.95 * len(lat_sorted)) - 1], 2),
        }

    text_40 = score_text_rows(
        [(r["label"], r["text"], 1 if r["label"] == "complete" else 0) for r in sample_40]
    )
    all_400_rows = (
        [("complete_real", r["text"], 1) for r in comp_rows]
        + [("incomplete_real", r["text"], 0) for r in incomp_rows]
        + [("backchannel_real", r["txt"].split("<")[0].strip(), 0) for r in bc_rows]
        + [("wait_real", r["txt"].split("<")[0].strip(), 0) for r in wait_rows]
    )
    text_400 = score_text_rows(all_400_rows)

    result: dict[str, Any] = {
        "evidence_level": "untouched_easyturn_real_held_out",
        "text_window_20plus20_jev_subset": {
            "selected_keys_sha256": sample_40_hash,
            "threshold_comparison_note": (
                "published_jev_reference uses threshold=0.80 (3/20 complete, 0/20 incomplete); "
                "mlx_onset_0_5b reports both threshold=0.40 (hysteresis trigger) and 0.80 "
                "so recall and incomplete false-trigger tradeoffs are directly comparable."
            ),
            "published_jev_reference": {
                "complete_ge_0_8": "3/20",
                "incomplete_ge_0_8": "0/20",
                "latency_p50_p95_ms": [326, 515],
            },
            "mlx_onset_0_5b_at_pause320ms": text_40,
        },
        "text_window_all_400_real": text_400,
    }

    if silero_model is not None and vosk_model_dir is not None:
        clip_specs: list[tuple[str, Path]] = []
        for cat, dir_name, rows_src in (
            ("complete_real", "complete", comp_rows),
            ("incomplete_real", "incomplete", incomp_rows),
        ):
            subset = rows_src[:max_audio_per_category] if max_audio_per_category else rows_src
            for r in subset:
                clip_specs.append(
                    (cat, easyturn_root / "testset" / dir_name / "real" / f"{r['key']}.wav")
                )

        arm_counts: dict[str, dict[str, int]] = {
            name: {"complete_real_commit": 0, "incomplete_real_false_commit": 0}
            for name in (
                "fixed_silero_640",
                "adaptive_640",
                "direct_asr_final",
                "onset_gate_mlx_fast_192",
                "onset_gate_mlx_480_960",
            )
        }
        if smartturn_model is not None:
            arm_counts["smartturn_v3_2_clip_0_8"] = {
                "complete_real_commit": 0,
                "incomplete_real_false_commit": 0,
            }
            arm_counts["smartturn_v3_2_hybrid"] = {
                "complete_real_commit": 0,
                "incomplete_real_false_commit": 0,
            }

        cat_totals = Counter(cat for cat, _ in clip_specs)
        tasks = [(idx, cat, str(wav_path)) for idx, (cat, wav_path) in enumerate(clip_specs)]
        n_workers = max(1, min(workers, os.cpu_count() or 1, len(tasks)))
        decoded_et: list[
            tuple[
                int,
                str,
                list[AcousticPoint],
                dict[int, tuple[int, str, bool]],
                int | None,
                bool | None,
                bool | None,
            ]
        ] = []
        if n_workers == 1:
            _init_decode_worker(
                str(silero_model),
                str(vosk_model_dir),
                str(smartturn_model) if smartturn_model else None,
            )
            decoded_et = [_decode_easyturn_item(t) for t in tasks]
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_decode_worker,
                initargs=(
                    str(silero_model),
                    str(vosk_model_dir),
                    str(smartturn_model) if smartturn_model else None,
                ),
            ) as pool:
                decoded_et = list(pool.map(_decode_easyturn_item, tasks, chunksize=8))

        latencies_audio: list[float] = []
        for _, cat, frames, asr_by_ms, first_final_ms, st_clip_0_8, st_hyb_fired in decoded_et:
            fixed_trace = replay_acoustic_endpoints(
                frames,
                config=AdaptiveGateConfig(probability_gain_per_noise_db=0.0),
                pause_deadline_ms=640,
            )
            adap_trace = replay_acoustic_endpoints(
                frames, config=AdaptiveGateConfig(), pause_deadline_ms=640
            )
            onset_fast_trace, fast_stats = replay_onset_gate_stream(
                frames,
                asr_by_ms,
                scorer,
                semantic_commit_probability=0.40,
                min_pause_ms=192,
                score_pause_ms=192,
                max_pause_ms=1200,
            )
            onset_bal_trace, onset_stats = replay_onset_gate_stream(frames, asr_by_ms, scorer)
            latencies_audio.extend(onset_stats["latencies_ms"])

            fired: dict[str, bool] = {
                "fixed_silero_640": bool(fixed_trace.endpoint_times_ms),
                "adaptive_640": bool(adap_trace.endpoint_times_ms),
                "direct_asr_final": first_final_ms is not None,
                "onset_gate_mlx_fast_192": bool(onset_fast_trace.endpoint_times_ms),
                "onset_gate_mlx_480_960": bool(onset_bal_trace.endpoint_times_ms),
            }
            if st_clip_0_8 is not None and st_hyb_fired is not None:
                fired["smartturn_v3_2_clip_0_8"] = st_clip_0_8
                fired["smartturn_v3_2_hybrid"] = st_hyb_fired

            key_field = (
                "complete_real_commit" if cat == "complete_real" else "incomplete_real_false_commit"
            )
            for arm_name, did_fire in fired.items():
                arm_counts[arm_name][key_field] += int(did_fire)

        result["real_audio_streaming_replay"] = {
            "clips": dict(cat_totals),
            "note": (
                "Short clips without trailing silence often hit EOF before a 640ms pause; "
                "Vosk streaming ASR + Silero run causally with zero EOF finalization."
            ),
            "arms": arm_counts,
            "mlx_latency_p50_ms": (
                round(sorted(latencies_audio)[len(latencies_audio) // 2], 2)
                if latencies_audio
                else None
            ),
        }
    return result


def evaluate_eot_bench_zh(
    parquet_path: Path,
    silero_model: Path,
    vosk_model_dir: Path,
    scorer: MlxOnsetScorer,
    *,
    smartturn_model: Path | None = None,
    max_turns: int | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Evaluate all arms on the exact same causal 32ms Silero + Vosk streams on eot-bench zh."""
    import pyarrow.parquet as pq

    full_table = pq.read_table(
        parquet_path, columns=["id", "audio", "language", "duration", "silence_spans", "words"]
    )
    n_rows = full_table.num_rows if max_turns is None else min(max_turns, full_table.num_rows)

    arm_names = [
        "fixed_silero_640",
        "adaptive_640",
        "direct_asr_final",
        "onset_gate_mlx_vosk_480_960",
        "onset_gate_mlx_words_480_960",
        "onset_gate_mlx_vosk_fast_192",
    ]
    if smartturn_model is not None:
        arm_names.extend(["smartturn_v3_2_hybrid", "smartturn_v3_2_bounded"])

    counts = {name: ArmCounts() for name in arm_names}
    paired_vs_fixed: dict[str, dict[str, dict[str, int]]] = {
        name: {
            "hold_at_least_640ms": {
                "jointly_evaluable": 0,
                "not_jointly_observed_preceding_speech": 0,
                "not_observed_at_label_deadline": 0,
                "both_endpoint": 0,
                "fixed_only_endpoint": 0,
                "dynamic_only_endpoint": 0,
                "neither_endpoint": 0,
            },
            "eot_at_least_640ms": {
                "jointly_evaluable": 0,
                "not_jointly_observed_preceding_speech": 0,
                "not_observed_at_label_deadline": 0,
                "both_endpoint": 0,
                "fixed_only_endpoint": 0,
                "dynamic_only_endpoint": 0,
                "neither_endpoint": 0,
            },
        }
        for name in arm_names
        if name != "fixed_silero_640"
    }

    tasks = [(idx, full_table["audio"][idx].as_py()["bytes"]) for idx in range(n_rows)]
    n_workers = max(1, min(workers, os.cpu_count() or 1, n_rows))
    decoded_items: dict[
        int,
        tuple[
            list[AcousticPoint],
            dict[int, tuple[int, str, bool]],
            int | None,
            tuple[int, ...] | None,
            tuple[int, ...] | None,
            list[float],
        ],
    ] = {}
    if n_workers == 1:
        _init_decode_worker(
            str(silero_model),
            str(vosk_model_dir),
            str(smartturn_model) if smartturn_model else None,
        )
        for task in tasks:
            i, frames, asr_by_ms, ff_ms, hyb_eps, bnd_eps, st_t = _decode_eot_item(task)
            decoded_items[i] = (frames, asr_by_ms, ff_ms, hyb_eps, bnd_eps, st_t)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_decode_worker,
            initargs=(
                str(silero_model),
                str(vosk_model_dir),
                str(smartturn_model) if smartturn_model else None,
            ),
        ) as pool:
            for i, frames, asr_by_ms, ff_ms, hyb_eps, bnd_eps, st_t in pool.map(
                _decode_eot_item, tasks, chunksize=8
            ):
                decoded_items[i] = (frames, asr_by_ms, ff_ms, hyb_eps, bnd_eps, st_t)

    hold_total = 0
    hold_long = 0
    eot_total = 0
    eot_long = 0
    total_audio_s = 0.0
    vosk_score_calls = 0
    vosk_latencies: list[float] = []
    vosk_naive_fires = 0
    vosk_hyst_fires = 0
    st_compute_ms: list[float] = []

    for idx in range(n_rows):
        frames, asr_by_ms, first_final_ms, hyb_eps, bnd_eps, st_t = decoded_items[idx]
        st_compute_ms.extend(st_t)
        duration_s = float(full_table["duration"][idx].as_py())
        total_audio_s += duration_s
        spans = eligible_spans(
            full_table["silence_spans"][idx].as_py(),
            audio_duration_ms=round(duration_s * 1000),
        )

        # Causal publisher word timestamps revealed strictly at word.end <= frame_ms
        raw_words = full_table["words"][idx].as_py() or []
        causal_words_by_ms: dict[int, tuple[int, str, bool]] = {}
        word_idx = 0
        acc_words: list[str] = []
        w_rev = 0
        for pt in frames:
            added = False
            while (
                word_idx < len(raw_words)
                and round(float(raw_words[word_idx]["end"]) * 1000) <= pt.observed_at_ms
            ):
                acc_words.append(str(raw_words[word_idx]["word"]))
                word_idx += 1
                added = True
            if added:
                w_rev += 1
                causal_words_by_ms[pt.observed_at_ms] = (w_rev, "".join(acc_words), False)

        fixed_trace = replay_acoustic_endpoints(
            frames,
            config=AdaptiveGateConfig(probability_gain_per_noise_db=0.0),
            pause_deadline_ms=640,
        )
        adaptive_trace = replay_acoustic_endpoints(
            frames, config=AdaptiveGateConfig(), pause_deadline_ms=640
        )
        direct_asr_trace = AcousticEndpointTrace(
            endpoint_times_ms=(first_final_ms,) if first_final_ms is not None else (),
            active_frame_times_ms=fixed_trace.active_frame_times_ms,
        )
        onset_vosk_trace, vosk_stats = replay_onset_gate_stream(frames, asr_by_ms, scorer)
        onset_words_trace, _ = replay_onset_gate_stream(frames, causal_words_by_ms, scorer)
        onset_fast_trace, _ = replay_onset_gate_stream(
            frames,
            asr_by_ms,
            scorer,
            semantic_commit_probability=0.40,
            min_pause_ms=192,
            score_pause_ms=192,
            max_pause_ms=1200,
        )

        vosk_score_calls += int(vosk_stats["score_calls"])
        vosk_latencies.extend(vosk_stats["latencies_ms"])
        vosk_naive_fires += int(vosk_stats["naive_fires"])
        vosk_hyst_fires += int(vosk_stats["hysteresis_fires"])

        traces: dict[str, AcousticEndpointTrace] = {
            "fixed_silero_640": fixed_trace,
            "adaptive_640": adaptive_trace,
            "direct_asr_final": direct_asr_trace,
            "onset_gate_mlx_vosk_480_960": onset_vosk_trace,
            "onset_gate_mlx_words_480_960": onset_words_trace,
            "onset_gate_mlx_vosk_fast_192": onset_fast_trace,
        }
        if hyb_eps is not None and bnd_eps is not None:
            traces["smartturn_v3_2_hybrid"] = AcousticEndpointTrace(
                hyb_eps, fixed_trace.active_frame_times_ms
            )
            traces["smartturn_v3_2_bounded"] = AcousticEndpointTrace(
                bnd_eps, fixed_trace.active_frame_times_ms
            )

        frame_times_ms = tuple(pt.observed_at_ms for pt in frames)
        for span in spans:
            if span.is_hold:
                hold_total += 1
                hold_long += span.end_ms - span.start_ms >= 640
            else:
                eot_total += 1
                eot_long += span.end_ms - span.start_ms >= 640
            for name, trace in traces.items():
                ep = endpoint_in_span(trace.endpoint_times_ms, span)
                add_span_outcome(counts[name], span, ep)
                add_evaluable_outcome(counts[name], span, trace)
                if name != "fixed_silero_640":
                    add_paired_evaluable(
                        paired_vs_fixed[name], span, fixed_trace, trace, frame_times_ms
                    )

    summary_arms = {
        name: {
            "hold_cutoffs_total": c.hold_cutoffs,
            "hold_cutoffs_short": c.hold_cutoffs_in_short_holds,
            "hold_long_observed": c.hold_long_observed,
            "hold_cutoffs_long_observed": c.hold_long_observed_cutoffs,
            "hold_cutoff_rate_long_pct": (
                round(c.hold_long_observed_cutoffs / c.hold_long_observed * 100.0, 1)
                if c.hold_long_observed
                else None
            ),
            "eot_detected_total": c.eot_detected_within_recording,
            "eot_long_observed": c.eot_long_observed,
            "eot_detected_long_observed": c.eot_long_observed_detected,
            "eot_detection_rate_long_pct": (
                round(c.eot_long_observed_detected / c.eot_long_observed * 100.0, 1)
                if c.eot_long_observed
                else None
            ),
            "eot_latency_p50_ms": _percentile(c.eot_latencies_ms, 50),
            "eot_latency_p95_ms": _percentile(c.eot_latencies_ms, 95),
        }
        for name, c in counts.items()
    }
    return {
        "evidence_level": "untouched_public_eot_bench_zh_span_alignment",
        "turns": n_rows,
        "audio_duration_s": round(total_audio_s, 3),
        "input_sha256": _sha256(parquet_path)[:16],
        "hold_spans_100ms_to_5s": hold_total,
        "hold_spans_ge_640ms": hold_long,
        "eot_spans_total": eot_total,
        "eot_spans_ge_640ms": eot_long,
        "arms": summary_arms,
        "paired_vs_fixed_640": paired_vs_fixed,
        "mlx_onset_streaming_stats": {
            "score_calls": vosk_score_calls,
            "latency_p50_ms": (
                round(sorted(vosk_latencies)[len(vosk_latencies) // 2], 2)
                if vosk_latencies
                else None
            ),
            "latency_p95_ms": (
                round(sorted(vosk_latencies)[math.ceil(0.95 * len(vosk_latencies)) - 1], 2)
                if vosk_latencies
                else None
            ),
            "naive_edge_fires": vosk_naive_fires,
            "hysteresis_edge_fires": vosk_hyst_fires,
        },
        "smartturn_compute_p50_ms": (
            round(sorted(st_compute_ms)[len(st_compute_ms) // 2], 2) if st_compute_ms else None
        ),
    }


def evaluate_smoothconv(
    smoothconv_dir: Path,
    silero_model: Path,
    vosk_model_dir: Path,
    scorer: MlxOnsetScorer,
    *,
    smartturn_model: Path | None = None,
) -> dict[str, Any]:
    """Compare Silero 640ms, SmartTurn v3.2, and MLX Onset Gate on SmoothConv recordings."""
    import vosk

    vosk.SetLogLevel(-1)
    vosk_model = vosk.Model(str(vosk_model_dir))
    st_scorer = LocalSmartTurnScorer(smartturn_model) if smartturn_model else None

    annotations = sorted(smoothconv_dir.rglob("*.json"))
    if not annotations:
        raise ValueError(f"No SmoothConv annotation JSON files found in {smoothconv_dir}")

    arm_names = [
        "unchanged_silero_640",
        "onset_gate_mlx_vosk_480_960",
        "onset_gate_mlx_vosk_fast_192",
    ]
    if st_scorer is not None:
        arm_names.append("smartturn_v3_2_bounded")

    totals: dict[str, dict[str, int]] = {
        name: {
            "complete_windows": 0,
            "complete_endpoint_within_window": 0,
            "incomplete_windows": 0,
            "incomplete_endpoint_before_resume": 0,
            "acoustic_unobserved_label_windows": 0,
        }
        for name in arm_names
    }
    channels = 0
    duration_ms_total = 0

    with tempfile.TemporaryDirectory(prefix="tp-smoothconv-") as tmp:
        scratch = Path(tmp)
        for ann in annotations:
            wav_path = ann.with_suffix(".wav")
            if not wav_path.is_file():
                continue
            segments = read_segments(ann)
            with wave.open(str(wav_path), "rb") as src:
                ch_count = src.getnchannels()
                duration_ms = round(src.getnframes() * 1000 / src.getframerate())
            for ch in sorted({s.channel_index for s in segments if s.channel_index is not None}):
                if ch >= ch_count:
                    continue
                speakers = {
                    s.speaker for s in segments if s.channel_index == ch and s.speaker != "unknown"
                }
                if len(speakers) != 1:
                    continue
                windows, _ = labeled_windows(
                    segments,
                    ch,
                    duration_ms,
                    completion_window_ms=1600,
                    min_observed_pause_ms=1200,
                )
                if not windows:
                    continue
                conv_wav = scratch / f"ch_{channels}.wav"
                subprocess.run(
                    [
                        "sox",
                        "-D",
                        "-v",
                        "0.5",
                        str(wav_path),
                        "-r",
                        "16000",
                        "-c",
                        "1",
                        "-b",
                        "16",
                        str(conv_wav),
                        "remix",
                        str(ch + 1),
                    ],
                    check=True,
                    capture_output=True,
                )
                frames, asr_by_ms, _, whole_f32 = _decode_causal_vosk(
                    conv_wav.read_bytes(), silero_model, vosk_model
                )
                channels += 1
                duration_ms_total += duration_ms

                traces: dict[str, AcousticEndpointTrace] = {
                    "unchanged_silero_640": replay_acoustic_endpoints(
                        frames,
                        config=AdaptiveGateConfig(probability_gain_per_noise_db=0.0),
                        pause_deadline_ms=640,
                    ),
                    "onset_gate_mlx_vosk_480_960": replay_onset_gate_stream(
                        frames, asr_by_ms, scorer
                    )[0],
                    "onset_gate_mlx_vosk_fast_192": replay_onset_gate_stream(
                        frames,
                        asr_by_ms,
                        scorer,
                        semantic_commit_probability=0.40,
                        min_pause_ms=192,
                        score_pause_ms=192,
                        max_pause_ms=1200,
                    )[0],
                }
                if st_scorer is not None:
                    st_bnd = replay_bounded_audio_endpoints(frames, whole_f32, st_scorer)
                    traces["smartturn_v3_2_bounded"] = AcousticEndpointTrace(
                        st_bnd.endpoint_times_ms, st_bnd.active_frame_times_ms
                    )
                for name, trace in traces.items():
                    s = summarize_endpoint_alignment(windows, trace)
                    for k in totals[name]:
                        totals[name][k] += int(s[k] or 0)

    return {
        "evidence_level": "untouched_smoothconv_cc_by_nc_diagnostic_only",
        "recordings": len(annotations),
        "single_speaker_channels": channels,
        "total_channel_duration_s": round(duration_ms_total / 1000.0, 2),
        "arms": totals,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adp-test", type=Path)
    parser.add_argument("--easyturn-root", type=Path)
    parser.add_argument("--eot-bench-parquet", type=Path)
    parser.add_argument("--smoothconv-dir", type=Path)
    parser.add_argument("--silero-model", type=Path)
    parser.add_argument("--vosk-model", type=Path)
    parser.add_argument("--smartturn-model", type=Path)
    parser.add_argument("--max-eot-turns", type=int)
    parser.add_argument("--max-easyturn-audio", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    scorer = MlxOnsetScorer(args.checkpoint)
    report: dict[str, Any] = {
        "schema": 1,
        "checkpoint": str(args.checkpoint),
        "model_load_ms": round(scorer.load_ms, 1),
        "tracks": {},
    }

    if args.adp_test is not None:
        report["tracks"]["adp_speaker_disjoint_test"] = benchmark_checkpoint(
            args.checkpoint, args.adp_test
        )

    if args.easyturn_root is not None:
        report["tracks"]["easyturn_real"] = evaluate_easyturn_real(
            args.easyturn_root,
            scorer,
            silero_model=args.silero_model,
            vosk_model_dir=args.vosk_model,
            smartturn_model=args.smartturn_model,
            max_audio_per_category=args.max_easyturn_audio,
            workers=args.workers,
        )

    if args.eot_bench_parquet is not None:
        if args.silero_model is None or args.vosk_model is None:
            parser.error("--eot-bench-parquet requires --silero-model and --vosk-model")
        report["tracks"]["eot_bench_zh"] = evaluate_eot_bench_zh(
            args.eot_bench_parquet,
            args.silero_model,
            args.vosk_model,
            scorer,
            smartturn_model=args.smartturn_model,
            max_turns=args.max_eot_turns,
            workers=args.workers,
        )

    if args.smoothconv_dir is not None:
        if args.silero_model is None or args.vosk_model is None:
            parser.error("--smoothconv-dir requires --silero-model and --vosk-model")
        report["tracks"]["smoothconv"] = evaluate_smoothconv(
            args.smoothconv_dir,
            args.silero_model,
            args.vosk_model,
            scorer,
            smartturn_model=args.smartturn_model,
        )

    report["total_eval_wall_s"] = round(time.perf_counter() - t0, 2)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
