from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Iterable

from oasis.scenario.agent_params import ScenarioAgentParams
from oasis.scenario.config import ScenarioEvent
from oasis.social_platform.platform import Platform


class ScenarioPersistence:
    """Stores scenario metadata alongside OASIS' native SQLite tables."""

    def __init__(self, platform: Platform):
        self.platform = platform
        self.utils = platform.pl_utils

    def ensure_tables(self) -> None:
        statements = [
            """
            CREATE TABLE IF NOT EXISTS scenario_event (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                step INTEGER,
                time TEXT,
                agent_id INTEGER,
                action_type TEXT,
                args_json TEXT,
                content TEXT,
                metadata_json TEXT,
                source TEXT DEFAULT 'preset',
                status TEXT DEFAULT 'pending'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS event_execution_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                step INTEGER,
                executed_at TEXT,
                success INTEGER,
                result_json TEXT,
                error TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS scenario_agent_profile (
                agent_id INTEGER PRIMARY KEY,
                role TEXT,
                active_multiplier REAL,
                exposure_multiplier REAL,
                post_tendency REAL,
                followers_count INTEGER,
                params_json TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS step_metrics (
                step INTEGER PRIMARY KEY,
                simulated_time TEXT,
                active_agents INTEGER,
                controlled_events INTEGER,
                llm_agents INTEGER,
                total_posts INTEGER,
                total_comments INTEGER,
                total_likes INTEGER,
                total_dislikes INTEGER,
                total_reposts INTEGER,
                kol_posts INTEGER,
                ordinary_posts INTEGER,
                news_posts INTEGER,
                actions_json TEXT
            )
            """,
        ]
        for statement in statements:
            self.utils._execute_db_command(statement, commit=True)

    def save_events(
        self,
        events: Iterable[ScenarioEvent],
        source: str = "preset",
    ) -> None:
        for event in events:
            self.save_event(event, source=source)

    def save_event(self, event: ScenarioEvent, source: str = "preset") -> None:
        event_data = event.to_dict()
        self.utils._execute_db_command(
            """
            INSERT OR REPLACE INTO scenario_event (
                event_id, event_type, step, time, agent_id, action_type,
                args_json, content, metadata_json, source, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(
                (SELECT status FROM scenario_event WHERE event_id = ?),
                'pending'
            ))
            """,
            (
                event.event_id,
                event.event_type.value,
                event.step,
                event.time,
                event_data.get("agent_id"),
                event_data.get("action_type"),
                json.dumps(event_data.get("args", {}), ensure_ascii=False),
                event.content,
                json.dumps(event.metadata, ensure_ascii=False),
                source,
                event.event_id,
            ),
            commit=True,
        )

    def mark_event_executed(
        self,
        event: ScenarioEvent,
        step: int,
        result: Any,
        success: bool = True,
        error: str | None = None,
    ) -> None:
        self.utils._execute_db_command(
            "UPDATE scenario_event SET status = ? WHERE event_id = ?",
            ("executed" if success else "failed", event.event_id),
            commit=True,
        )
        self.utils._execute_db_command(
            """
            INSERT INTO event_execution_log (
                event_id, step, executed_at, success, result_json, error
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                step,
                datetime.now().isoformat(timespec="seconds"),
                1 if success else 0,
                json.dumps(_json_safe(result), ensure_ascii=False),
                error,
            ),
            commit=True,
        )

    def save_agent_profiles(
        self,
        profiles: dict[int, ScenarioAgentParams],
    ) -> None:
        rows = []
        for params in profiles.values():
            rows.append((
                params.agent_id,
                params.role.value,
                params.active_multiplier,
                params.exposure_multiplier,
                params.post_tendency,
                params.followers_count,
                json.dumps(params.to_dict(), ensure_ascii=False),
            ))
        self.utils._execute_many_db_command(
            """
            INSERT OR REPLACE INTO scenario_agent_profile (
                agent_id, role, active_multiplier, exposure_multiplier,
                post_tendency, followers_count, params_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
            commit=True,
        )
        for params in profiles.values():
            if params.followers_count > 0:
                self.utils._execute_db_command(
                    "UPDATE user SET num_followers = ? WHERE agent_id = ?",
                    (params.followers_count, params.agent_id),
                    commit=True,
                )

    def save_step_metrics(self, metrics: dict[str, Any]) -> None:
        self.utils._execute_db_command(
            """
            INSERT OR REPLACE INTO step_metrics (
                step, simulated_time, active_agents, controlled_events,
                llm_agents, total_posts, total_comments, total_likes,
                total_dislikes, total_reposts, kol_posts, ordinary_posts,
                news_posts, actions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metrics["step"],
                metrics.get("simulated_time"),
                metrics.get("active_agents", 0),
                metrics.get("controlled_events", 0),
                metrics.get("llm_agents", 0),
                metrics.get("total_posts", 0),
                metrics.get("total_comments", 0),
                metrics.get("total_likes", 0),
                metrics.get("total_dislikes", 0),
                metrics.get("total_reposts", 0),
                metrics.get("kol_posts", 0),
                metrics.get("ordinary_posts", 0),
                metrics.get("news_posts", 0),
                json.dumps(metrics.get("actions", {}), ensure_ascii=False),
            ),
            commit=True,
        )


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return str(value)
