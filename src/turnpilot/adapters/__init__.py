"""Zero-dependency host adapters for wiring TurnPilot into voice pipelines.

These adapters translate host-specific events into causal TurnPilot observations
and map side-effect-free Decision objects into host-oriented action directives.
They never own transport, playback, ASR, LLM, TTS, or cancellation state.
"""

from turnpilot.adapters.bridge import BridgeSnapshot, TurnBridge
from turnpilot.adapters.livekit import LiveKitTurnAction, LiveKitTurnAdapter
from turnpilot.adapters.pipecat import PipecatAction, PipecatTurnAdapter

__all__ = [
    "BridgeSnapshot",
    "LiveKitTurnAction",
    "LiveKitTurnAdapter",
    "PipecatAction",
    "PipecatTurnAdapter",
    "TurnBridge",
]
