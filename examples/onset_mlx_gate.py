"""Local Apple Silicon MLX 0.5B LoRA + causal marker-head Onset Gate trainer & scorer.

Trains a single-pass causal last-token classifier on 1-4 frame rolling
timestamped onset windows exported by ``audio-data-pipeline`` (``adp export-onset``).
Reads only the final causal hidden state -> 4 marker logits
(``commit``, ``clarify``, ``backchannel``, ``ignore``) with zero free-text generation.

Requires optional ``mlx`` and ``mlx-lm`` packages on Apple Silicon; never imported
by core ``turnpilot`` modules and never bundles weights inside Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from turnpilot.onset_gate import (
    HysteresisConfig,
    OnsetMarkerProbabilities,
    OnsetWindowSlice,
    StreamingOnsetGate,
    format_onset_window_prompt,
    marker_logits_to_probabilities,
)

DEFAULT_BASE_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
MARKER_NAMES = ("commit", "clarify", "backchannel", "ignore")


@dataclass(frozen=True, slots=True)
class OnsetTrainingSample:
    """One 1-4 frame rolling window with causal last-frame marker labels."""

    turn_id: str
    speaker_id: str
    scenario: str
    slices: tuple[OnsetWindowSlice, ...]
    labels: tuple[float, float, float, float]
    sample_weight: float
    prompt: str


@dataclass(frozen=True, slots=True)
class MlxOnsetConfig:
    """Serializable configuration for a trained local MLX Onset Gate checkpoint."""

    base_model: str = DEFAULT_BASE_MODEL
    hidden_size: int = 896
    lora_layers: int = 8
    lora_rank: int = 8
    lora_scale: float = 16.0
    lora_dropout: float = 0.05
    strip_terminal_punctuation: bool = True
    max_seq_len: int = 160


def load_onset_jsonl(
    path: Path,
    *,
    strip_terminal_punctuation: bool = True,
) -> list[OnsetTrainingSample]:
    """Load adp export-onset JSONL windows into immutable typed samples."""
    samples: list[OnsetTrainingSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            frames = tuple(
                OnsetWindowSlice(
                    timestamp_ms=int(item["timestamp_ms"]),
                    transcript_revision=int(item["transcript_revision"]),
                    text=str(item["text"]),
                    pause_ms=int(item["pause_ms"]),
                    speech_active=bool(item.get("speech_active", False)),
                )
                for item in row["frames"]
            )
            label_dict = row["labels"]
            labels = (
                float(label_dict.get("commit", 0.0)),
                float(label_dict.get("clarify", 0.0)),
                float(label_dict.get("backchannel", 0.0)),
                float(label_dict.get("ignore", 0.0)),
            )
            prompt = format_onset_window_prompt(
                frames, strip_terminal_punctuation=strip_terminal_punctuation
            )
            samples.append(
                OnsetTrainingSample(
                    turn_id=str(row["turn_id"]),
                    speaker_id=str(row.get("speaker_id", "unknown")),
                    scenario=str(row.get("scenario", "unknown")),
                    slices=frames,
                    labels=labels,
                    sample_weight=float(row.get("sample_weight", 1.0)),
                    prompt=prompt,
                )
            )
    return samples


def _roc_auc(scores: list[float], targets: list[int]) -> float | None:
    positives = [s for s, y in zip(scores, targets, strict=True) if y == 1]
    negatives = [s for s, y in zip(scores, targets, strict=True) if y == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _pr_auc(scores: list[float], targets: list[int]) -> float | None:
    total_pos = sum(targets)
    if total_pos == 0 or total_pos == len(targets):
        return None
    paired = sorted(zip(scores, targets, strict=True), key=lambda pair: -pair[0])
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for _, y in paired:
        if y == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return area


def compute_binary_metrics(
    scores: Sequence[float],
    targets: Sequence[int],
    *,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Compute precision, recall, F1, false-positive rate, ROC-AUC, and PR-AUC."""
    score_list = [float(s) for s in scores]
    target_list = [int(y) for y in targets]
    if not score_list:
        raise ValueError("cannot compute metrics on empty predictions")
    tp = sum(s >= threshold and y == 1 for s, y in zip(score_list, target_list, strict=True))
    fp = sum(s >= threshold and y == 0 for s, y in zip(score_list, target_list, strict=True))
    fn = sum(s < threshold and y == 1 for s, y in zip(score_list, target_list, strict=True))
    tn = sum(s < threshold and y == 0 for s, y in zip(score_list, target_list, strict=True))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / len(score_list)
    roc = _roc_auc(score_list, target_list)
    pr = _pr_auc(score_list, target_list)
    return {
        "count": len(score_list),
        "positives": tp + fn,
        "negatives": fp + tn,
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
    }


def evaluate_hysteresis_chatter(
    turn_sequences: dict[str, list[tuple[OnsetWindowSlice, float, int]]],
    *,
    trigger_threshold: float = 0.40,
    release_threshold: float = 0.30,
) -> dict[str, Any]:
    """Compare naive edge triggers against StreamingOnsetGate(0.40/0.30) on turn rollouts."""
    naive_total_fires = 0
    naive_multi_fire_turns = 0
    naive_premature_fires = 0
    gate_total_fires = 0
    gate_multi_fire_turns = 0
    gate_premature_fires = 0
    total_turns = 0

    for turn_id, steps in turn_sequences.items():
        if not steps:
            continue
        total_turns += 1
        ref = ("eval", turn_id, 0)
        from turnpilot.models import TurnRef

        turn_ref = TurnRef(ref[0], ref[1], ref[2])
        gate = StreamingOnsetGate(
            HysteresisConfig(
                trigger_threshold=trigger_threshold,
                release_threshold=release_threshold,
            )
        )
        naive_active = False
        naive_fires_here = 0
        naive_early_here = False
        gate_early_here = False
        for slice_obs, p_commit, label_commit in steps:
            now_active = p_commit >= trigger_threshold
            if now_active and not naive_active:
                naive_fires_here += 1
                if label_commit == 0:
                    naive_early_here = True
            naive_active = now_active

            out = gate.observe(
                turn_ref,
                slice_obs,
                OnsetMarkerProbabilities(complete_probability=p_commit),
            )
            if out.fired and label_commit == 0:
                gate_early_here = True
        naive_total_fires += naive_fires_here
        naive_multi_fire_turns += int(naive_fires_here > 1)
        naive_premature_fires += int(naive_early_here)
        gate_total_fires += gate.fire_count
        gate_multi_fire_turns += int(gate.fire_count > 1)
        gate_premature_fires += int(gate_early_here)

    return {
        "turns": total_turns,
        "naive_total_fires": naive_total_fires,
        "naive_multi_fire_turns": naive_multi_fire_turns,
        "naive_premature_fire_turns": naive_premature_fires,
        "hysteresis_total_fires": gate_total_fires,
        "hysteresis_multi_fire_turns": gate_multi_fire_turns,
        "hysteresis_premature_fire_turns": gate_premature_fires,
    }


def _import_mlx() -> tuple[Any, Any, Any, Any, Any, Any]:
    import importlib

    try:
        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        optim = importlib.import_module("mlx.optimizers")
        mlx_lm = importlib.import_module("mlx_lm")
        tuner_utils = importlib.import_module("mlx_lm.tuner.utils")
        mlx_utils = importlib.import_module("mlx.utils")
    except ImportError as exc:
        raise RuntimeError(
            "MLX dependencies required; run via `uv run --no-project --python 3.12 --with mlx-lm`"
        ) from exc
    return mx, nn, optim, mlx_lm, tuner_utils.linear_to_lora_layers, mlx_utils.tree_flatten


def _build_mlx_wrapper(backbone: Any, hidden_size: int) -> Any:
    mx, nn, _, _, _, _ = _import_mlx()
    nn_module: Any = nn.Module

    def init_fn(self: Any, base: Any, dim: int) -> None:
        nn_module.__init__(self)
        self.backbone = base
        self.head = nn.Linear(dim, len(MARKER_NAMES))

    def call_fn(self: Any, tokens: Any, last_idx: Any) -> Any:
        hidden = self.backbone.model(tokens)
        batch_idx = mx.arange(tokens.shape[0])
        last_hidden = hidden[batch_idx, last_idx, :]
        return self.head(last_hidden)

    cls = type("OnsetCausalMarkerHead", (nn_module,), {"__init__": init_fn, "__call__": call_fn})
    return cls(backbone, hidden_size)


class MlxOnsetScorer:
    """Single-pass causal Apple Silicon MLX Onset Gate scorer."""

    def __init__(
        self,
        checkpoint_dir: Path | None = None,
        *,
        base_model: str = DEFAULT_BASE_MODEL,
        strip_terminal_punctuation: bool = True,
        max_seq_len: int = 160,
        model_tag: str = "mlx-qwen2.5-0.5b-onset-lora",
    ) -> None:
        mx, _, _, mlx_lm, linear_to_lora_layers, _ = _import_mlx()
        self._mx = mx
        self._model_tag = model_tag
        t0 = time.perf_counter()

        if checkpoint_dir is not None:
            cfg = json.loads((checkpoint_dir / "onset_config.json").read_text(encoding="utf-8"))
            base_model = str(cfg["base_model"])
            strip_terminal_punctuation = bool(cfg.get("strip_terminal_punctuation", True))
            max_seq_len = int(cfg.get("max_seq_len", 160))
            lora_layers = int(cfg["lora_layers"])
            lora_rank = int(cfg["lora_rank"])
            lora_scale = float(cfg["lora_scale"])
            lora_dropout = float(cfg.get("lora_dropout", 0.0))
            hidden_size = int(cfg["hidden_size"])
        else:
            lora_layers = 0
            lora_rank = 8
            lora_scale = 16.0
            lora_dropout = 0.0
            hidden_size = 896

        backbone, tokenizer = mlx_lm.load(base_model)
        backbone.freeze()
        if lora_layers > 0:
            linear_to_lora_layers(
                backbone,
                num_layers=lora_layers,
                config={"rank": lora_rank, "scale": lora_scale, "dropout": lora_dropout},
            )
        hidden_size = int(getattr(backbone.model, "hidden_size", hidden_size))
        self._wrapper = _build_mlx_wrapper(backbone, hidden_size)
        if checkpoint_dir is not None:
            adapters_path = checkpoint_dir / "adapters.safetensors"
            if adapters_path.is_file():
                self._wrapper.backbone.load_weights(str(adapters_path), strict=False)
            head_path = checkpoint_dir / "marker_head.safetensors"
            if head_path.is_file():
                self._wrapper.head.load_weights(str(head_path), strict=True)
        self._wrapper.eval()
        self.tokenizer = tokenizer
        self.strip_terminal_punctuation = strip_terminal_punctuation
        self.max_seq_len = max_seq_len
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def score_prompt_logits(self, prompt: str) -> tuple[list[float], float]:
        mx = self._mx
        ids = self.tokenizer.encode(prompt)
        if len(ids) > self.max_seq_len:
            ids = ids[-self.max_seq_len :]
        tokens = mx.array([ids], dtype=mx.int32)
        last_idx = mx.array([len(ids) - 1], dtype=mx.int32)
        started = time.perf_counter()
        logits = self._wrapper(tokens, last_idx)[0]
        mx.eval(logits)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return [float(x) for x in logits.tolist()], latency_ms

    def score_window(self, window: Sequence[OnsetWindowSlice]) -> OnsetMarkerProbabilities:
        prompt = format_onset_window_prompt(
            window, strip_terminal_punctuation=self.strip_terminal_punctuation
        )
        logits, latency_ms = self.score_prompt_logits(prompt)
        return marker_logits_to_probabilities(logits, latency_ms=latency_ms, model=self._model_tag)


def _collate_batch(
    samples: Sequence[OnsetTrainingSample],
    tokenizer: Any,
    max_seq_len: int,
    mx: Any,
) -> tuple[Any, Any, Any, Any]:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    encoded: list[list[int]] = []
    for sample in samples:
        ids = tokenizer.encode(sample.prompt)
        if len(ids) > max_seq_len:
            ids = ids[-max_seq_len:]
        encoded.append(ids)
    max_len = max(len(ids) for ids in encoded)
    padded = [ids + [pad_id] * (max_len - len(ids)) for ids in encoded]
    last_idx = [len(ids) - 1 for ids in encoded]
    targets = [list(sample.labels) for sample in samples]
    weights = [sample.sample_weight for sample in samples]
    return (
        mx.array(padded, dtype=mx.int32),
        mx.array(last_idx, dtype=mx.int32),
        mx.array(targets, dtype=mx.float32),
        mx.array(weights, dtype=mx.float32),
    )


def _evaluate_wrapper(
    wrapper: Any,
    samples: Sequence[OnsetTrainingSample],
    tokenizer: Any,
    max_seq_len: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    mx, _, _, _, _, _ = _import_mlx()
    wrapper.eval()
    all_probs: list[list[float]] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        toks, last_idx, _, _ = _collate_batch(batch, tokenizer, max_seq_len, mx)
        logits = wrapper(toks, last_idx)
        probs = mx.sigmoid(logits)
        mx.eval(probs)
        all_probs.extend(probs.tolist())

    commit_scores = [p[0] for p in all_probs]
    commit_targets = [int(s.labels[0] >= 0.5) for s in samples]
    overall = compute_binary_metrics(commit_scores, commit_targets, threshold=0.40)

    by_window: dict[str, Any] = {}
    for w_size in sorted({len(s.slices) for s in samples}):
        idx_list = [i for i, s in enumerate(samples) if len(s.slices) == w_size]
        by_window[str(w_size)] = compute_binary_metrics(
            [commit_scores[i] for i in idx_list],
            [commit_targets[i] for i in idx_list],
            threshold=0.40,
        )

    by_scenario: dict[str, Any] = {}
    for scen in sorted({s.scenario for s in samples}):
        idx_list = [i for i, s in enumerate(samples) if s.scenario == scen]
        preds = [commit_scores[i] >= 0.40 for i in idx_list]
        targs = [commit_targets[i] == 1 for i in idx_list]
        by_scenario[scen] = {
            "count": len(idx_list),
            "trigger_rate_at_0_40": round(sum(preds) / len(idx_list), 4),
            "target_commit_rate": round(sum(targs) / len(idx_list), 4),
            "accuracy_at_0_40": round(
                sum(p == y for p, y in zip(preds, targs, strict=True)) / len(idx_list), 4
            ),
        }

    turn_sequences: dict[str, list[tuple[OnsetWindowSlice, float, int]]] = defaultdict(list)
    for sample, score in zip(samples, commit_scores, strict=True):
        turn_sequences[sample.turn_id].append(
            (sample.slices[-1], score, int(sample.labels[0] >= 0.5))
        )
    for seq in turn_sequences.values():
        seq.sort(key=lambda item: item[0].timestamp_ms)
    chatter = evaluate_hysteresis_chatter(turn_sequences)

    return {
        "commit_overall": overall,
        "by_window_size": by_window,
        "by_scenario": by_scenario,
        "hysteresis_rollout": chatter,
    }


def _save_checkpoint(
    wrapper: Any,
    cfg: MlxOnsetConfig,
    output_dir: Path,
    metadata: dict[str, Any],
) -> None:
    mx, _, _, _, _, tree_flatten = _import_mlx()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainable_backbone = dict(tree_flatten(wrapper.backbone.trainable_parameters()))
    head_params = {k: v for k, v in tree_flatten(wrapper.head.parameters())}
    mx.save_safetensors(str(output_dir / "adapters.safetensors"), trainable_backbone)
    mx.save_safetensors(str(output_dir / "marker_head.safetensors"), head_params)
    full_cfg = asdict(cfg)
    full_cfg.update(metadata)
    (output_dir / "onset_config.json").write_text(
        json.dumps(full_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def train_onset_mlx_lora(
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-4,
    lora_layers: int = 8,
    lora_rank: int = 8,
    lora_scale: float = 16.0,
    max_seq_len: int = 160,
    seed: int = 42,
    eval_every_steps: int = 150,
    max_steps: int | None = None,
    test_path: Path | None = None,
) -> dict[str, Any]:
    """Train MLX LoRA + last-token causal marker head and optionally benchmark on test_path."""
    mx, nn, optim, mlx_lm, linear_to_lora_layers, tree_flatten = _import_mlx()
    rng = random.Random(seed)
    mx.random.seed(seed)

    train_samples = load_onset_jsonl(train_path, strip_terminal_punctuation=True)
    val_samples = load_onset_jsonl(val_path, strip_terminal_punctuation=True)
    if not train_samples or not val_samples:
        raise ValueError("train and val datasets must be non-empty")

    t_load0 = time.perf_counter()
    backbone, tokenizer = mlx_lm.load(base_model)
    backbone.freeze()
    linear_to_lora_layers(
        backbone,
        num_layers=lora_layers,
        config={"rank": lora_rank, "scale": lora_scale, "dropout": 0.05},
    )
    hidden_size = int(getattr(backbone.model, "hidden_size", 896))
    wrapper = _build_mlx_wrapper(backbone, hidden_size)
    cfg = MlxOnsetConfig(
        base_model=base_model,
        hidden_size=hidden_size,
        lora_layers=lora_layers,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        lora_dropout=0.05,
        strip_terminal_punctuation=True,
        max_seq_len=max_seq_len,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    total_params = sum(p.size for _, p in tree_flatten(wrapper.parameters()))
    trainable_params = sum(p.size for _, p in tree_flatten(wrapper.trainable_parameters()))

    marker_weights = mx.array([2.2, 1.0, 1.0, 1.2], dtype=mx.float32)

    def loss_fn(model: Any, toks: Any, last_idx: Any, targets: Any, weights: Any) -> Any:
        logits = model(toks, last_idx)
        bce = nn.losses.binary_cross_entropy(logits, targets, reduction="none")
        weighted_markers = mx.sum(bce * marker_weights, axis=-1) / mx.sum(marker_weights)
        return mx.mean(weighted_markers * weights)

    total_steps = epochs * math.ceil(len(train_samples) / batch_size)
    if max_steps is not None and max_steps > 0:
        total_steps = min(total_steps, max_steps)
    schedule = optim.cosine_decay(
        learning_rate, decay_steps=max(1, total_steps), end=learning_rate * 0.1
    )
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(wrapper, loss_fn)

    # Zero-shot untrained baseline before gradient steps
    zero_shot_val = _evaluate_wrapper(wrapper, val_samples, tokenizer, max_seq_len)
    best_score = -1.0
    best_step = 0
    best_val = zero_shot_val
    step_history: list[dict[str, Any]] = []
    step_times_ms: list[float] = []

    step = 0
    t_train0 = time.perf_counter()
    stop_early = False
    for epoch in range(1, epochs + 1):
        shuffled = list(train_samples)
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            toks, last_idx, targets, weights = _collate_batch(batch, tokenizer, max_seq_len, mx)
            wrapper.train()
            ts = time.perf_counter()
            loss, grads = loss_and_grad(wrapper, toks, last_idx, targets, weights)
            optimizer.update(wrapper, grads)
            mx.eval(wrapper.parameters(), optimizer.state, loss)
            step_times_ms.append((time.perf_counter() - ts) * 1000.0)
            step += 1

            hit_cap = max_steps is not None and max_steps > 0 and step >= max_steps
            is_eval = (
                step % eval_every_steps == 0
                or hit_cap
                or (epoch == epochs and start + batch_size >= len(shuffled))
            )
            if is_eval:
                val_metrics = _evaluate_wrapper(wrapper, val_samples, tokenizer, max_seq_len)
                f1 = float(val_metrics["commit_overall"]["f1"])
                pr_auc = float(val_metrics["commit_overall"]["pr_auc"] or 0.0)
                score = 0.6 * f1 + 0.4 * pr_auc
                step_history.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "train_loss": round(float(loss.item()), 4),
                        "val_f1": f1,
                        "val_pr_auc": pr_auc,
                        "val_roc_auc": val_metrics["commit_overall"]["roc_auc"],
                    }
                )
                print(
                    f"[epoch {epoch}/{epochs} step {step}/{total_steps}] "
                    f"loss={loss.item():.4f} val_f1={f1:.4f} val_pr_auc={pr_auc:.4f}",
                    file=sys.stderr,
                )
                if score > best_score:
                    best_score = score
                    best_step = step
                    best_val = val_metrics
                    _save_checkpoint(
                        wrapper,
                        cfg,
                        output_dir,
                        {
                            "best_step": best_step,
                            "total_steps": step,
                            "best_val_commit": best_val["commit_overall"],
                        },
                    )
            if hit_cap:
                stop_early = True
                break
        if stop_early:
            break

    train_wall_s = time.perf_counter() - t_train0
    result: dict[str, Any] = {
        "evidence_level": "local_mlx_0.5b_lora_prototype",
        "base_model": base_model,
        "checkpoint_dir": str(output_dir),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_params / total_params * 100.0, 4),
        "train_windows": len(train_samples),
        "val_windows": len(val_samples),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_steps": step,
        "best_step": best_step,
        "model_load_ms": round(load_ms, 1),
        "train_wall_s": round(train_wall_s, 2),
        "train_step_mean_ms": round(sum(step_times_ms) / len(step_times_ms), 1),
        "zero_shot_val": zero_shot_val,
        "best_val": best_val,
        "step_history": step_history,
        "peak_mlx_memory_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
    }

    if test_path is not None:
        result["held_out_test"] = benchmark_checkpoint(output_dir, test_path)
    return result


def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return float(ordered[idx])


def benchmark_checkpoint(
    checkpoint_dir: Path,
    test_path: Path,
    *,
    latency_samples: int = 120,
) -> dict[str, Any]:
    """Benchmark saved MLX checkpoint on held-out windows + latency + hysteresis chatter."""
    mx, _, _, _, _, _ = _import_mlx()
    mx.reset_peak_memory()
    scorer = MlxOnsetScorer(checkpoint_dir)
    test_samples = load_onset_jsonl(
        test_path, strip_terminal_punctuation=scorer.strip_terminal_punctuation
    )
    if not test_samples:
        raise ValueError("test dataset must be non-empty")

    # Warm up single-step causal forward pass
    for sample in test_samples[:10]:
        _ = scorer.score_window(sample.slices)

    latencies: list[float] = []
    latencies_by_win: dict[int, list[float]] = defaultdict(list)
    for sample in test_samples[: min(latency_samples, len(test_samples))]:
        out = scorer.score_window(sample.slices)
        latencies.append(out.latency_ms)
        latencies_by_win[len(sample.slices)].append(out.latency_ms)

    # Full held-out accuracy across all test_samples
    commit_scores: list[float] = []
    commit_targets: list[int] = []
    pause_scores: list[float] = []
    turn_sequences: dict[str, list[tuple[OnsetWindowSlice, float, int]]] = defaultdict(list)
    for sample in test_samples:
        out = scorer.score_window(sample.slices)
        commit_scores.append(out.complete_probability)
        target = int(sample.labels[0] >= 0.5)
        commit_targets.append(target)
        # Heuristic pause baseline (>=320ms and not speaking)
        last_slice = sample.slices[-1]
        pause_scores.append(
            1.0 if (not last_slice.speech_active and last_slice.pause_ms >= 320) else 0.0
        )
        turn_sequences[sample.turn_id].append((last_slice, out.complete_probability, target))

    for seq in turn_sequences.values():
        seq.sort(key=lambda item: item[0].timestamp_ms)

    by_window = {}
    for w_size in sorted({len(s.slices) for s in test_samples}):
        idxs = [i for i, s in enumerate(test_samples) if len(s.slices) == w_size]
        by_window[str(w_size)] = compute_binary_metrics(
            [commit_scores[i] for i in idxs],
            [commit_targets[i] for i in idxs],
            threshold=0.40,
        )

    by_scenario = {}
    for scen in sorted({s.scenario for s in test_samples}):
        idxs = [i for i, s in enumerate(test_samples) if s.scenario == scen]
        preds = [commit_scores[i] >= 0.40 for i in idxs]
        targs = [commit_targets[i] == 1 for i in idxs]
        by_scenario[scen] = {
            "count": len(idxs),
            "trigger_rate_at_0_40": round(sum(preds) / len(idxs), 4),
            "accuracy_at_0_40": round(
                sum(p == y for p, y in zip(preds, targs, strict=True)) / len(idxs), 4
            ),
        }

    # Hysteresis boundary chatter benchmark (both synthetic 10-step oscillation & held-out turns)
    oscillating = [0.22, 0.42, 0.36, 0.41, 0.34, 0.43, 0.31, 0.44, 0.25, 0.46]
    naive_osc_fires = 0
    prev = False
    for val in oscillating:
        cur = val >= 0.40
        if cur and not prev:
            naive_osc_fires += 1
        prev = cur
    from turnpilot.models import TurnRef

    osc_gate = StreamingOnsetGate(HysteresisConfig(0.40, 0.30))
    osc_ref = TurnRef("bench", "osc-boundary", 0)
    for idx, val in enumerate(oscillating):
        osc_gate.observe(
            osc_ref,
            OnsetWindowSlice(100 * (idx + 1), 1, f"step-{idx}", pause_ms=240),
            OnsetMarkerProbabilities(complete_probability=val),
        )

    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "test_file_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest()[:16],
        "load_ms": round(scorer.load_ms, 1),
        "latency_ms": {
            "samples": len(latencies),
            "p50": round(_percentile(latencies, 50), 2),
            "p95": round(_percentile(latencies, 95), 2),
            "p99": round(_percentile(latencies, 99), 2),
            "mean": round(sum(latencies) / len(latencies), 2),
            "by_window_p50_ms": {
                str(w): round(_percentile(vals, 50), 2)
                for w, vals in sorted(latencies_by_win.items())
            },
        },
        "memory": {
            "mlx_active_mb": round(mx.get_active_memory() / (1024 * 1024), 1),
            "mlx_peak_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
            "process_max_rss_mb": round(max_rss_mb, 1),
        },
        "pause_heuristic_320ms": compute_binary_metrics(
            pause_scores, commit_targets, threshold=0.5
        ),
        "mlx_onset_lora": compute_binary_metrics(commit_scores, commit_targets, threshold=0.40),
        "by_window_size": by_window,
        "by_scenario": by_scenario,
        "hysteresis_rollout": evaluate_hysteresis_chatter(turn_sequences),
        "hysteresis_boundary_oscillation": {
            "naive_0_40_fires": naive_osc_fires,
            "hysteresis_0_40_0_30_fires": osc_gate.fire_count,
            "chatter_reduction_pct": round(
                (1.0 - osc_gate.fire_count / naive_osc_fires) * 100.0, 1
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train MLX 0.5B LoRA + causal marker head")
    p_train.add_argument("--train", type=Path, required=True)
    p_train.add_argument("--val", type=Path, required=True)
    p_train.add_argument("--test", type=Path)
    p_train.add_argument("--output-dir", type=Path, required=True)
    p_train.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=2e-4)
    p_train.add_argument("--lora-layers", type=int, default=8)
    p_train.add_argument("--lora-rank", type=int, default=8)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--eval-every", type=int, default=150)
    p_train.add_argument("--max-steps", type=int)
    p_train.add_argument("--report-out", type=Path)

    p_bench = sub.add_parser("benchmark", help="Benchmark trained MLX checkpoint")
    p_bench.add_argument("--checkpoint", type=Path, required=True)
    p_bench.add_argument("--test", type=Path, required=True)
    p_bench.add_argument("--report-out", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "train":
        report = train_onset_mlx_lora(
            args.train,
            args.val,
            args.output_dir,
            base_model=args.base_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            lora_layers=args.lora_layers,
            lora_rank=args.lora_rank,
            seed=args.seed,
            eval_every_steps=args.eval_every,
            max_steps=args.max_steps,
            test_path=args.test,
        )
    else:
        report = benchmark_checkpoint(args.checkpoint, args.test)

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
