from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from oasis.scenario.api import ScenarioRuntime, _ensure_evaluation_allowed


def test_evaluation_guard_allows_paused_running_task():
    runtime = ScenarioRuntime(
        runner=SimpleNamespace(paused=True),
        task=SimpleNamespace(done=lambda: False),
    )

    _ensure_evaluation_allowed(runtime)


def test_evaluation_guard_rejects_unpaused_running_task():
    runtime = ScenarioRuntime(
        runner=SimpleNamespace(paused=False),
        task=SimpleNamespace(done=lambda: False),
    )

    with pytest.raises(HTTPException) as exc_info:
        _ensure_evaluation_allowed(runtime)

    assert exc_info.value.status_code == 409
