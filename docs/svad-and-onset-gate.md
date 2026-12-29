# TurnPilot · 200ms 异步 SVAD 噪声否决与流式 Onset Gate 契约

本文说明 TurnPilot 在全双工语音轮次仲裁中新增的两项核心机制：**200ms 有界异步 SVAD 噪声否决通道**（含 `clear_transcript` 清屏语义）与 **零依赖流式 Onset Gate 滞回双阈值运行时契约**。

![TurnPilot SVAD 与 Onset Gate 架构与实测图](assets/svad_onset_architecture.png)

## 1. 200ms 异步 SVAD 噪声否决通道

- **核心模型**（`src/turnpilot/models.py`）：
  - 新增 `NoiseVetoSignal(ref, received_at_ms, is_background_noise, confidence, source="svad")`，与声学 VAD（`AcousticSignal`）解耦，支持旁路声纹/背景人声检测器异步上报。
  - `Decision` 新增 `clear_transcript: bool = False`，用于明确通知宿主清空此前推送到前端的局部识别文本。
- **有界等待策略**（`src/turnpilot/policy.py`、`src/turnpilot/action_gate.py`）：
  - `PolicyConfig` 新增 `noise_veto_wait_ms: int = 200` 与 `require_noise_veto_wait: bool = False`。
  - 决策优先级：
    1. 若同轮 `NoiseVetoSignal.is_background_noise=True` 已到达，立即返回 `DirectiveKind.IGNORE_USER_TURN` 且 `clear_transcript=True`；
    2. 若 ASR 终稿先到且开启等待，在 `now_ms - transcript.available_at_ms < noise_veto_wait_ms` 窗口内返回 `WAIT`（reason=`await_noise_veto`），不抢跑下游 LLM；
    3. 一旦 `noise_veto.is_background_noise=False` 到达或超过 200ms 硬上限，立即按正常策略放行 `COMMIT_USER_TURN`，确保正常语音不引入超限延迟。

## 2. StreamingOnsetGate 滞回双阈值运行时契约

- **核心模块**（`src/turnpilot/onset_gate.py`）：
  - `OnsetWindowSlice`：维护每轮 1–4 帧带时间戳的声学/ASR 滚动窗口，新轮次自动重置。
  - `OnsetMarkerProbabilities`：承接本地 0.5B–0.8B 流式小模型单次因果前向输出的归一化概率（`complete_probability`、`clarification_probability`、`backchannel_probability`、`ignore_probability`），零自由文本生成开销。
  - `HysteresisConfig(trigger_threshold=0.40, release_threshold=0.30, max_window_frames=4)`：采用上升沿触发（`>= 0.40`）与滞回释放（`< 0.30`）双阈值，锁存期间在 `[0.30, 0.40)` 死区波动不会重复触发，并将输出直接投影为标准 `SemanticSignal`，零破坏性接入既有 `TurnPolicy` / `ProvisionalActionGate`。

## 3. 实测验证结果

运行 `PYTHONPATH=src python3 scripts/benchmark_svad_and_onset.py` 实测：

| 指标 | 基线 (无 SVAD / 单阈值 0.40) | 升级后 (SVAD 200ms + 滞回 0.40/0.30) | 收益 |
| --- | --- | --- | --- |
| 背景噪声拦截并触发清屏率 (20 轮) | 0.0% | 100.0% | **+100.0 pp** |
| 边界抖动流误触发次数 (10 步) | 5 次 | 2 次 | **-60.0% 抖动** |
| `StreamingOnsetGate` 单步运行时开销 | — | 5.12 µs / step | **可忽略 CPU 开销** |
| 全量单测与代码规范 | — | **275/275 passed** / `ruff` 0 告警 | **零回归** |
