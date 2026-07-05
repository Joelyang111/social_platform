from __future__ import annotations

from datetime import datetime
from math import ceil
from typing import Iterable

from oasis.scenario.config import ScenarioEvent, event_from_dict


class ScenarioEventQueue:
    """Step-indexed queue for news events and node controls."""

    def __init__(
        self,
        events: Iterable[ScenarioEvent | dict] | None = None,
        start_time: datetime | None = None,
        step_minutes: int = 10,
    ) -> None:
        self.start_time = start_time or datetime.now()
        self.step_minutes = step_minutes
        self._events: list[ScenarioEvent] = []
        self._executed: set[str] = set()
        if events:
            for event in events:
                self.add_event(event)

    @property
    def events(self) -> list[ScenarioEvent]:
        return list(self._events)

    def add_event(self, event: ScenarioEvent | dict) -> ScenarioEvent:
        scenario_event = event_from_dict(event) if isinstance(event, dict) else event
        normalized = self._normalize_event_step(scenario_event)
        self._events.append(normalized)
        self._events.sort(key=lambda item: (item.step or 0, item.event_id))
        return normalized

    def due_events(self, step: int) -> list[ScenarioEvent]:
        result = [
            event for event in self._events
            if event.event_id not in self._executed and event.step == step
        ]
        for event in result:
            self._executed.add(event.event_id)
        return result

    def mark_unexecuted(self, event_id: str) -> None:
        self._executed.discard(event_id)

    def _normalize_event_step(self, event: ScenarioEvent) -> ScenarioEvent:
        if event.step is not None:
            return event
        if not event.time:
            event.step = 0
            return event
        event_time = datetime.fromisoformat(event.time)
        delta_minutes = (event_time - self.start_time).total_seconds() / 60
        normalized_step = max(0, int(ceil(delta_minutes / self.step_minutes)))
        event.step = normalized_step
        return event
