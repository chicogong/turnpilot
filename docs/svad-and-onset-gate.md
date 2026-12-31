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
  - `normalize_onset_text` / `format_onset_window_prompt` / `marker_logits_to_probabilities` / `CausalOnsetRunner`：提供零依赖的 CJK 流式文本空格归一化（不消除英文空格）、时间平移不变的相对时间戳提示词格式（`[+dtms rev=N speech|pause=Xms]`）、4 路 logit sigmoid 投影以及带单步推理接入协议 `OnsetMarkerScorer` 的因果运行器。

## 3. 合成控制基准验证

运行 `PYTHONPATH=src python3 scripts/benchmark_svad_and_onset.py` 实测：

| 指标 | 基线 (无 SVAD / 单阈值 0.40) | 升级后 (SVAD 200ms + 滞回 0.40/0.30) | 收益 |
| --- | --- | --- | --- |
| 背景噪声拦截并触发清屏率 (20 轮) | 0.0% | 100.0% | **+100.0 pp** |
| 边界抖动流误触发次数 (10 步) | 5 次 | 2 次 | **-60.0% 抖动** |
| `StreamingOnsetGate` 单步运行时开销 | — | 5.12 µs / step | **可忽略 CPU 开销** |
| 核心全量单测与代码规范 | — | **281/281 passed** / `ruff` & `mypy` 0 告警 | **零回归** |

## 4. 本地 M3 Pro MLX 0.5B LoRA 流式 Marker Gate 原型（`examples/onset_mlx_gate.py`）

为验证本地 0.5B 模型单次因果前向（跳过 `lm_head` 词表投影与自回归采样，仅在最终因果 token 隐状态 `h[-1]` 上接 4 路线性头输出 `[commit, clarify, backchannel, ignore]` logits）替代/兜底远端 Jev 的可行性，在 Apple M3 Pro（36 GB 统一内存）上使用 Apache-2.0 的 `mlx-community/Qwen2.5-0.5B-Instruct-4bit` 进行了 LoRA 训练与实测（权重与数据集均保存在仓外临时目录，不入 Git）：

- **训练配置与去偏**：基于 `audio-data-pipeline` `adp export-onset` 导出的说话人隔离 1–4 帧滚动窗口（`seed-tts-eval` + `Easy-Turn synthetic`），按 `1..4` 帧长度、`192..680 ms` 停顿分布与去标点文本均匀平衡构造 `3,403` 训练窗口 / `548` 验证窗口，启用末帧因果加权 BCE 损失，冻结底座并仅微调顶层 8 层 LoRA（`rank=8`, `scale=16`）与线性头（可训练参数 `1.470M / 494.036M = 0.298%`，适配器 `5.88 MB` + 分类头 `14.5 KB`）。
- **验证集与 M3 Pro 单步实测**：
  - 450 步训练耗时 `7m 09s`，验证集（548 窗口）达到 `F1 = 0.9640`、`ROC-AUC = 0.9964`、`PR-AUC = 0.9942`。
  - **单步因果前向延迟**：1–4 帧窗口（120 样本）实测 **`P50 = 22.84 ms`、`P95 = 45.86 ms`**（按窗口大小：`w=1: 12.70 ms`、`w=2: 17.95 ms`、`w=3: 22.65 ms`、`w=4: 28.93 ms`）；`Easy-Turn real` 单帧文本窗口（400 样本） **`P50 = 11.27 ms`、`P95 = 13.87 ms`**；`eot-bench zh` 全流式推理（1,899 次调用） **`P50 = 32.45 ms`、`P95 = 49.36 ms`**，显著快于远端 Jev（`326 / 515 ms`）与 CPU Smart Turn v3.2（`62.43 ms P50`）。
  - **内存占用**：MLX 活跃内存 `542.6 MB`、MLX 峰值 `775.2 MB`、进程峰值 RSS `917.0 MB`。

## 5. 留出集同口径对比评测（`examples/onset_heldout_eval.py`）

在完全未参与训练与调参的四个留出评测集上，同因果时钟对比纯 Silero 640 ms、`AdaptiveSpeechGate`、`Direct Final ASR`（Vosk）、本地 `Smart Turn v3.2 CPU` 与 `StreamingOnsetGate + MLX 0.5B LoRA`（所有结果仅代表离线因果回放或文本窗口对比，非真实设备端到端人工动作收益宣称）：

- **因果时钟修复与重跑状态**：`examples/onset_heldout_eval.py` 的 `replay_onset_gate_stream()` 已完成因果时钟修复并通过回归单测（将单步推理耗时真实计入流式回放时钟、向上对齐至下一观测帧，并在用户复说、ASR 修订更新或轮次提交时丢弃过期在途结果，与 `Smart Turn` 对照口径一致）。因本仓不入库 MLX checkpoint 与外部留出集原始数据，**因果时钟已修复并过单测，下表留出集实测数字待提供数据与模型路径后重跑更新**。
- **Easy-Turn 同子集误触发与阈值口径差异披露**：在 20+20 同子集（SHA-256 `32d69183...`）文本窗口对比中，远端 Jev 参考采用 **`0.80` 阈值**（`3/20` complete、`0/20` incomplete），而下表本地 MLX 0.5B Onset Gate 评测采用滞回触发 **`0.40` 阈值**（`12/20` complete，同时伴随 **`5/20`（25.0%）未说完误触发**）。二者阈值口径不同（`0.8` vs `0.4`），对外引用时须同时披露 `5/20` 误触发与阈值差异；后续重跑脚本已同步输出 `0.40` 与 `0.80` 双阈值指标。

| 留出轨道 | 基线参考 | `StreamingOnsetGate + MLX 0.5B LoRA` 实测（待因果时钟修复后重跑更新） | 关键结论与诚实边界 |
| --- | --- | --- | --- |
| **`adp export-onset` 说话人隔离测试集**（1,405 窗口 / 301 未知说话人） | 320 ms 停顿启发式：`Acc 97.94%`, `F1 0.9494`, `FPR 2.56%` | **`Acc 98.43%`**, **`F1 0.9611`**, `Precision 0.9252`, `Recall 1.0000`, **`FPR 1.94%`**, `ROC-AUC 1.0000`, `PR-AUC 0.9999`；背景噪声 **`100%`** 拦截 | 跨未见过说话人显著压低假阳性并保持 100% 背景噪声拒止 |
| **`Easy-Turn real` 同子集 20+20 文本窗口**（SHA-256 `32d69183...`） | 远端 Jev（**阈值 `>=0.80`**）：`3/20` complete, `0/20` incomplete, `326/515 ms` | 阈值 **`>=0.40`**：**`12/20` complete**, **`5/20` incomplete 误触发（25.0%）**, `F1 0.6486`, `ROC-AUC 0.7200`, **`11.03 / 14.54 ms`** | 延迟降低约 **29.5x**；须注意 **阈值口径差异（`0.8` vs `0.4`）** 与无标点单窗口下 **`5/20` 未说完误触发**权衡，不可脱离口径单看召回 |
| **`Easy-Turn real` 全量 400 条文本窗口**（150 完结 + 150 未完 + 50 附和 + 50 等待） | — | **`Acc 84.25%`**, `F1 0.7742`, `ROC-AUC 0.8913`, `PR-AUC 0.8668`（`complete 108/150`, `incomplete 20/150`, `backchannel 0/50`, `wait 1/50`） | 对话附和（0/50）与等待类句式（1/50）抑制稳定；Real WAV 端到端 Vosk 流式回放中 `fast_192` 触发 `43/150` 完结（对比 Silero `14/150`）但也受小模型 Vosk 识别残缺影响误触发 `36/150` |
| **`eot-bench zh` 验证集 344 轮**（4,029.17 s，755 hold / 99 >=640ms，344 eot / 313 >=640ms） | `Fixed/Adaptive 640`：`87/99` (87.9%) 长 hold、`310/313` (99.0%) EOT、`612/684 ms`；`SmartTurn hybrid`：**`61/99` (61.6%)** 长 hold、`302/313` (96.5%) EOT、`464/956 ms`；`Direct Final ASR`：`27/99` hold、`187/313` (59.7%) EOT、`820/1340 ms` | **`480/960ms` 策略**：**`311/313` (99.4%) EOT**、`472 / 700 ms` P50/P95（较 Silero EOT 中位延迟 **-140 ms**），`92/99` (92.9%) 长 hold / `176/755` 总 hold；`192ms` 策略：`276/648 ms` EOT 但 `401/755` hold 误切 | **核心洞察**：纯文本 0.5B Onset Gate 显著加快真 EOT 响应并高于 Direct ASR 召回（99.4% vs 59.7%），但因缺乏声学基频/韵律延续线索，遇到句中可独立成句的停顿子句（无论 Vosk 或因果真值词 `92/99`）仍比纯音频韵律模型 `SmartTurn`（`61/99`）更容易在 `hold` 处切分 |
| **`SmoothConv` 6 条多通道长对话**（CC BY-NC 4.0，607.1 s，48 完结 / 17 未完） | `Unchanged Silero 640`：`48/48` 完结、`8/17` 未完切分；`SmartTurn bounded`：`48/48` 完结、**`7/17`** 未完切分 | `480/960ms` 策略：`48/48` 完结、`10/17` 未完切分（`192ms`：`12/17`） | 与 `eot-bench` 一致：文本语义门控适合高速替代远端 Jev，而在句中 `hold` 抑制上仍需与声学韵律特征联合 |
