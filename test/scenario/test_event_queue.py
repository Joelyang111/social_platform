from datetime import datetime

from oasis.scenario import NewsEvent, ScenarioEventQueue


def test_event_queue_normalizes_time_to_step():
    queue = ScenarioEventQueue(
        start_time=datetime.fromisoformat("2026-01-01T09:00:00"),
        step_minutes=10,
    )

    event = queue.add_event(
        NewsEvent(
            time="2026-01-01T09:25:00",
            content="A timed news event.",
        )
    )

    assert event.step == 3
    assert queue.due_events(2) == []
    assert [item.event_id for item in queue.due_events(3)] == [event.event_id]
    assert queue.due_events(3) == []
