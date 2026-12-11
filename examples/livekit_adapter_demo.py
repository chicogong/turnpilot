"""Self-contained demo of wiring LiveKitTurnAdapter without importing LiveKit."""

from __future__ import annotations

from turnpilot import AudioQuality, TurnRef
from turnpilot.adapters import LiveKitTurnAdapter


def main() -> None:
    adapter = LiveKitTurnAdapter()
    adapter.begin_turn(TurnRef(session_id="lk-room-1", turn_id="turn-1", generation=0), now_ms=0)

    adapter.on_user_speech_started(now_ms=100, audio_quality=AudioQuality.CLEAR)
    adapter.on_user_speech_stopped(now_ms=500, audio_quality=AudioQuality.CLEAR)
    adapter.on_interim_transcript("Can you reschedule my", now_ms=620)

    action = adapter.poll(now_ms=650, speech_active=False)
    print(
        f"t=650ms  -> kind={action.kind.value} "
        f"suggested_wait_ms={action.suggested_wait_ms} reason={action.reason}"
    )

    adapter.on_final_transcript("Can you reschedule my 3pm meeting?", now_ms=740)
    adapter.poll(now_ms=760, speech_active=False)
    action = adapter.on_semantic_score(
        now_ms=760,
        complete_probability=0.95,
        model="demo-semantic-judge",
    )
    print(
        f"t=760ms  -> kind={action.kind.value} "
        f"should_commit={action.should_commit} reason={action.reason}"
    )


if __name__ == "__main__":
    main()
