# Host Adapters (`turnpilot.adapters`)

TurnPilot stays a provider-neutral, zero-dependency decision layer. The `turnpilot.adapters` package provides thin, side-effect-free bridges so voice hosts (Pipecat, LiveKit Agents, or custom WebRTC/WebSocket pipelines) can feed causal events into `TurnPolicy` or `ProvisionalActionGate` without duplicating session lifecycle, transport, playback, or cancellation state.

## Design Boundaries

- **Zero runtime dependencies**: No `pipecat` or `livekit-agents` import is required, and no third-party model weights are bundled.
- **Host owns turn identity**: Callers always supply `TurnRef(session_id, turn_id, generation)` via `begin_turn(...)`.
- **Causal & side-effect-free**: Out-of-order acoustic timestamps and stale transcript revisions are ignored; every call returns an immutable directive (`Decision`, `PipecatAction`, or `LiveKitTurnAction`) for the host to validate and execute.

## Core Bridge: `TurnBridge`

`TurnBridge` translates incremental host events (`on_vad`, `on_transcript`, `on_semantic`, `on_assistant_state`) into immutable `HostState`, `AcousticSignal`, `TranscriptSignal`, and `SemanticSignal` observations and evaluates them via `TurnPolicy` (or an optional `ProvisionalActionGate`).

```python
from turnpilot import AudioQuality, TurnRef
from turnpilot.adapters import TurnBridge

bridge = TurnBridge()
bridge.begin_turn(TurnRef(session_id="s1", turn_id="t1", generation=0), now_ms=0)
bridge.on_vad(100, speech_active=True, audio_quality=AudioQuality.CLEAR)
bridge.on_vad(500, speech_active=False, audio_quality=AudioQuality.CLEAR)
bridge.on_transcript(620, "Book a table for two.", is_final=True)
bridge.on_vad(720, speech_active=False)
bridge.on_semantic(720, complete_probability=0.95, model="my-judge")

snap = bridge.snapshot(now_ms=720)
if snap.is_current:
    print(snap.decision.kind, snap.decision.reason)
```

## Pipecat Integration (`PipecatTurnAdapter`)

`PipecatTurnAdapter` accepts duck-typed Pipecat frame objects via `on_frame(frame, now_ms=...)` (`UserStartedSpeakingFrame`, `UserStoppedSpeakingFrame`, `InterimTranscriptionFrame`, `TranscriptionFrame`, `BotStartedSpeakingFrame`, `BotStoppedSpeakingFrame`) and returns a `PipecatAction` with explicit flags:

- `emit_user_turn_commit`: commit the user turn to LLM generation
- `emit_interruption`: yield/interrupt assistant playback on verified near-end barge-in
- `clarification_mode`: `"none" | "audio" | "meaning"`
- `should_ignore`: ignore unaddressed side-talk
- `should_nudge`: nudge the user after an unanswered assistant question

See [examples/pipecat_adapter_demo.py](../examples/pipecat_adapter_demo.py) for a runnable walkthrough.

## LiveKit Agents Integration (`LiveKitTurnAdapter`)

`LiveKitTurnAdapter` maps LiveKit-style VAD, STT, and `agent_state_changed` events (`initializing`, `listening`, `thinking`, `speaking`) into `LiveKitTurnAction`, including `suggested_wait_ms` hints when TurnPilot recommends holding (`WAIT`).

See [examples/livekit_adapter_demo.py](../examples/livekit_adapter_demo.py) for a runnable walkthrough.
