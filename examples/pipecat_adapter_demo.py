"""Self-contained demo of wiring PipecatTurnAdapter without importing Pipecat."""

from __future__ import annotations

from dataclasses import dataclass

from turnpilot import AudioQuality, TurnRef
from turnpilot.adapters import PipecatTurnAdapter


@dataclass(frozen=True)
class UserStartedSpeakingFrame:
    pass


@dataclass(frozen=True)
class UserStoppedSpeakingFrame:
    pass


@dataclass(frozen=True)
class TranscriptionFrame:
    text: str


def main() -> None:
    adapter = PipecatTurnAdapter()
    adapter.begin_turn(TurnRef(session_id="demo-session", turn_id="turn-1", generation=0), now_ms=0)

    adapter.on_frame(UserStartedSpeakingFrame(), now_ms=100, audio_quality=AudioQuality.CLEAR)
    adapter.on_frame(UserStoppedSpeakingFrame(), now_ms=600, audio_quality=AudioQuality.CLEAR)
    adapter.on_frame(TranscriptionFrame(text="What is the weather in Tokyo?"), now_ms=720)

    action = adapter.tick(now_ms=850, speech_active=False)
    print(f"t=850ms  -> kind={action.kind.value} reason={action.reason}")

    action = adapter.on_semantic(
        now_ms=860,
        complete_probability=0.94,
        model="demo-semantic-judge",
    )
    print(
        f"t=860ms  -> kind={action.kind.value} "
        f"commit={action.emit_user_turn_commit} reason={action.reason}"
    )


if __name__ == "__main__":
    main()
