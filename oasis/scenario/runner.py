from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from oasis.environment.env import OasisEnv
from oasis.environment.env_action import LLMAction, ManualAction
from oasis.environment.make import make
from oasis.scenario.agent_params import (
    AgentRole,
    ScenarioAgentParams,
    apply_agent_roles,
    ensure_news_source_agent,
)
from oasis.scenario.config import (
    NodeControlEvent,
    NewsEvent,
    ScenarioConfig,
    ScenarioEvent,
    ScenarioEventType,
)
from oasis.scenario.event_queue import ScenarioEventQueue
from oasis.scenario.metrics import collect_step_metrics
from oasis.scenario.profiles import build_audience_agent_graph
from oasis.scenario.persistence import ScenarioPersistence
from oasis.social_agent.agent import SocialAgent
from oasis.social_agent.agents_generator import (
    generate_reddit_agent_graph,
    generate_twitter_agent_graph,
)
from oasis.social_platform.channel import Channel
from oasis.social_platform.platform import Platform
from oasis.social_platform.typing import ActionType


@dataclass
class ScenarioStepResult:
    step: int
    simulated_time: str
    events: list[dict[str, Any]]
    control_results: list[Any]
    llm_agent_ids: list[int]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "simulated_time": self.simulated_time,
            "events": self.events,
            "control_results": self.control_results,
            "llm_agent_ids": self.llm_agent_ids,
            "metrics": self.metrics,
        }


class ScenarioRunner:
    """Runs OASIS with a scenario event queue wrapped around env.step."""

    def __init__(
        self,
        env: OasisEnv,
        config: ScenarioConfig,
        kol_agent_ids: set[int] | None = None,
    ):
        self.env = env
        self.config = config
        self.kol_agent_ids = set(kol_agent_ids or set())
        self.event_queue = ScenarioEventQueue(
            config.events,
            start_time=config.simulation.start_datetime,
            step_minutes=config.simulation.step_minutes,
        )
        self.persistence: ScenarioPersistence | None = None
        self.news_source_agent_id: int | None = None
        self.agent_profiles: dict[int, ScenarioAgentParams] = {}
        self.current_step = 0
        self.is_started = False
        self.is_closed = False
        self.paused = False
        self.rng = random.Random(config.simulation.random_seed)

    @classmethod
    async def from_config(
        cls,
        config: ScenarioConfig,
        model=None,
        reset_database: bool = True,
    ) -> "ScenarioRunner":
        available_actions = ActionType.get_default_twitter_actions()
        kol_agent_ids: set[int] = set()
        if config.audience.enabled:
            audience = await build_audience_agent_graph(
                config,
                model=model,
                available_actions=available_actions,
            )
            agent_graph = audience.agent_graph
            kol_agent_ids = audience.kol_agent_ids
        else:
            agent_graph = await _generate_agent_graph_from_profile(
                profile_path=config.profile_path,
                model=model,
                available_actions=available_actions,
            )
        ensure_news_source_agent(
            agent_graph,
            model=model,
            available_actions=[ActionType.CREATE_POST],
        )

        db_path = os.path.abspath(config.database_path)
        os.environ["OASIS_DB_PATH"] = db_path
        if reset_database and os.path.exists(db_path):
            os.remove(db_path)

        channel = Channel()
        platform = Platform(
            db_path=db_path,
            channel=channel,
            start_time=config.simulation.start_datetime,
            recsys_type=config.simulation.recsys_type,
        )
        env = make(
            agent_graph=agent_graph,
            platform=platform,
            database_path=db_path,
            semaphore=max(1, int(config.simulation.llm_concurrency)),
        )
        return cls(
            env=env,
            config=config,
            kol_agent_ids=kol_agent_ids,
        )

    async def reset(self) -> None:
        if self.is_started:
            return
        self.news_source_agent_id = ensure_news_source_agent(
            self.env.agent_graph,
            available_actions=[ActionType.CREATE_POST],
        )
        await self.env.reset()
        self.persistence = ScenarioPersistence(self.env.platform)
        self.persistence.ensure_tables()
        self.persistence.save_events(self.event_queue.events, source="preset")
        self.agent_profiles = apply_agent_roles(
            self.env.agent_graph,
            self.config.kol,
            random_seed=self.config.simulation.random_seed,
            exclude_agent_ids=[self.news_source_agent_id],
            kol_agent_ids=(
                self.kol_agent_ids if self.config.audience.enabled else None
            ),
        )
        self.persistence.save_agent_profiles(self.agent_profiles)
        self.is_started = True

    async def run_step(self) -> ScenarioStepResult:
        if not self.is_started:
            await self.reset()
        if self.is_closed:
            raise RuntimeError("ScenarioRunner is already closed.")
        if self.paused:
            raise RuntimeError("ScenarioRunner is paused.")

        step = self.current_step
        simulated_time = self._simulated_time_for_step(step)
        due_events = self.event_queue.due_events(step)
        event_actions = self._build_event_actions(due_events)

        control_results: list[Any] = []
        controlled_agent_ids: list[int] = []
        execution_events: list[ScenarioEvent] = []
        news_post_ids: list[int] = []
        if event_actions:
            control_actions, execution_events = self._actions_by_agent(event_actions)
            controlled_agent_ids = [agent.social_agent_id for _, agent, _ in event_actions]
            control_results = await self.env.step(
                control_actions,
                advance_clock=False,
                update_recommendations=True,
            )
            self._persist_event_results(execution_events, control_results, step)
            news_post_ids = _news_post_ids_from_results(
                execution_events,
                control_results,
            )

        llm_agents = self._select_llm_agents()
        news_exposed_agent_ids = self._expose_news_to_active_agents(
            news_post_ids,
            llm_agents,
        )
        update_recommendations_for_llm = not news_exposed_agent_ids
        if llm_agents:
            llm_actions = {agent: LLMAction() for agent in llm_agents}
            await self.env.step(
                llm_actions,
                advance_clock=True,
                update_recommendations=update_recommendations_for_llm,
            )
        else:
            await self.env.step(
                {},
                advance_clock=True,
                update_recommendations=True,
            )

        active_agent_ids = controlled_agent_ids + [
            agent.social_agent_id for agent in llm_agents
        ]
        metrics = collect_step_metrics(
            self.env.platform,
            step=step,
            simulated_time=simulated_time,
            active_agent_ids=active_agent_ids,
            controlled_events=len(due_events),
            llm_agents=len(llm_agents),
        )
        metrics["news_exposed_agents"] = len(news_exposed_agent_ids)
        metrics["news_exposed_agent_ids"] = news_exposed_agent_ids
        if self.persistence:
            self.persistence.save_step_metrics(metrics)

        self.current_step += 1
        return ScenarioStepResult(
            step=step,
            simulated_time=simulated_time,
            events=[event.to_dict() for event in due_events],
            control_results=control_results,
            llm_agent_ids=[agent.social_agent_id for agent in llm_agents],
            metrics=metrics,
        )

    async def run(self, steps: int | None = None) -> list[ScenarioStepResult]:
        if not self.is_started:
            await self.reset()
        limit = steps if steps is not None else self.config.simulation.total_steps
        results = []
        for _ in range(limit):
            if self.current_step >= self.config.simulation.total_steps:
                break
            results.append(await self.run_step())
        return results

    def add_event(self, event: ScenarioEvent | dict, source: str = "runtime") -> ScenarioEvent:
        if source == "runtime":
            if isinstance(event, dict):
                if event.get("step") is None and not event.get("time"):
                    event["step"] = self.current_step
                elif event.get("step") is not None and event["step"] < self.current_step:
                    event["step"] = self.current_step
            elif event.step is None and not event.time:
                event.step = self.current_step
            elif event.step is not None and event.step < self.current_step:
                event.step = self.current_step
        added = self.event_queue.add_event(event)
        if self.persistence:
            self.persistence.save_event(added, source=source)
        return added

    async def close(self) -> None:
        if self.is_closed:
            return
        await self.env.close()
        self.is_closed = True

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def _build_event_actions(
        self,
        events: list[ScenarioEvent],
    ) -> list[tuple[ScenarioEvent, SocialAgent, ManualAction]]:
        actions: list[tuple[ScenarioEvent, SocialAgent, ManualAction]] = []
        for event in events:
            if event.event_type == ScenarioEventType.NEWS_EVENT:
                action = self._news_event_action(event)
                agent = self.env.agent_graph.get_agent(self.news_source_agent_id)
            elif event.event_type == ScenarioEventType.NODE_CONTROL:
                action = self._node_control_action(event)
                agent = self.env.agent_graph.get_agent(event.agent_id)
            else:
                continue
            actions.append((event, agent, action))
        return actions

    def _news_event_action(self, event: ScenarioEvent) -> ManualAction:
        assert isinstance(event, NewsEvent) or event.event_type == ScenarioEventType.NEWS_EVENT
        return ManualAction(
            action_type=ActionType.CREATE_POST,
            action_args={"content": event.content},
        )

    def _node_control_action(self, event: ScenarioEvent) -> ManualAction:
        assert isinstance(event, NodeControlEvent)
        args = dict(event.args)
        if event.content and "content" not in args:
            args["content"] = event.content
        return ManualAction(
            action_type=_parse_action_type(event.action_type),
            action_args=args,
        )

    def _actions_by_agent(
        self,
        event_actions: list[tuple[ScenarioEvent, SocialAgent, ManualAction]],
    ) -> tuple[dict[SocialAgent, ManualAction | list[ManualAction]], list[ScenarioEvent]]:
        actions: dict[SocialAgent, ManualAction | list[ManualAction]] = {}
        execution_events_by_agent: dict[SocialAgent, list[ScenarioEvent]] = {}
        for event, agent, action in event_actions:
            if agent not in actions:
                actions[agent] = action
                execution_events_by_agent[agent] = []
            else:
                existing = actions[agent]
                if isinstance(existing, list):
                    existing.append(action)
                else:
                    actions[agent] = [existing, action]
            execution_events_by_agent[agent].append(event)

        execution_events: list[ScenarioEvent] = []
        for agent in actions:
            execution_events.extend(execution_events_by_agent[agent])
        return actions, execution_events

    def _persist_event_results(
        self,
        events: list[ScenarioEvent],
        results: list[Any],
        step: int,
    ) -> None:
        if not self.persistence:
            return
        for event, result in zip(events, results):
            success = not isinstance(result, Exception)
            error = str(result) if isinstance(result, Exception) else None
            self.persistence.mark_event_executed(
                event,
                step=step,
                result=result,
                success=success,
                error=error,
            )

    def _expose_news_to_active_agents(
        self,
        news_post_ids: list[int],
        llm_agents: list[SocialAgent],
    ) -> list[int]:
        if not news_post_ids or not llm_agents:
            return []
        ratio = max(
            0.0,
            min(1.0, float(self.config.simulation.news_exposure_ratio)),
        )
        if ratio <= 0:
            return []

        exposed_count = min(len(llm_agents), math.ceil(len(llm_agents) * ratio))
        exposed_agents = self.rng.sample(llm_agents, exposed_count)
        exposed_agent_ids = [agent.social_agent_id for agent in exposed_agents]

        placeholders = ", ".join("?" for _ in exposed_agent_ids)
        self.env.platform.pl_utils._execute_db_command(
            f"DELETE FROM rec WHERE user_id IN ({placeholders})",
            tuple(exposed_agent_ids),
            commit=True,
        )
        rows = [
            (agent_id, post_id)
            for agent_id in exposed_agent_ids
            for post_id in news_post_ids
        ]
        self.env.platform.pl_utils._execute_many_db_command(
            "INSERT OR IGNORE INTO rec (user_id, post_id) VALUES (?, ?)",
            rows,
            commit=True,
        )
        return exposed_agent_ids

    def _select_llm_agents(self) -> list[SocialAgent]:
        max_agents = self.config.simulation.max_llm_agents_per_step
        if max_agents <= 0:
            return []

        candidates: list[SocialAgent] = []
        weights: list[float] = []
        for agent_id, agent in self.env.agent_graph.get_agents():
            if agent_id == self.news_source_agent_id:
                continue
            role = getattr(agent, "oasis_scenario_role", AgentRole.ORDINARY.value)
            if role == AgentRole.NEWS_SOURCE.value:
                continue
            candidates.append(agent)
            weights.append(max(0.01, float(
                getattr(agent, "oasis_scenario_active_multiplier", 1.0)
            )))

        if not candidates:
            return []
        count = min(max_agents, len(candidates))
        return _weighted_sample_without_replacement(
            candidates,
            weights,
            count,
            self.rng,
        )

    def _simulated_time_for_step(self, step: int) -> str:
        dt = self.config.simulation.start_datetime + timedelta(
            minutes=self.config.simulation.step_minutes * step
        )
        return dt.isoformat(timespec="minutes")


def _parse_action_type(action_type: str | ActionType) -> ActionType:
    if isinstance(action_type, ActionType):
        return action_type
    try:
        return ActionType(action_type)
    except ValueError:
        return ActionType[action_type]


def _news_post_ids_from_results(
    events: list[ScenarioEvent],
    results: list[Any],
) -> list[int]:
    post_ids: list[int] = []
    for event, result in zip(events, results):
        if event.event_type != ScenarioEventType.NEWS_EVENT:
            continue
        if isinstance(result, Exception) or not isinstance(result, dict):
            continue
        post_id = result.get("post_id")
        if post_id is not None:
            post_ids.append(int(post_id))
    return post_ids


async def _generate_agent_graph_from_profile(
    profile_path: str,
    model,
    available_actions: list[ActionType],
):
    suffix = Path(profile_path).suffix.lower()
    if suffix == ".json":
        return await generate_reddit_agent_graph(
            profile_path=profile_path,
            model=model,
            available_actions=available_actions,
        )
    return await generate_twitter_agent_graph(
        profile_path=profile_path,
        model=model,
        available_actions=available_actions,
    )


def _weighted_sample_without_replacement(
    items: list[SocialAgent],
    weights: list[float],
    count: int,
    rng: random.Random,
) -> list[SocialAgent]:
    remaining = list(zip(items, weights))
    selected: list[SocialAgent] = []
    for _ in range(count):
        total = sum(weight for _, weight in remaining)
        if total <= 0:
            index = rng.randrange(len(remaining))
        else:
            threshold = rng.random() * total
            cumulative = 0.0
            index = 0
            for idx, (_, weight) in enumerate(remaining):
                cumulative += weight
                if cumulative >= threshold:
                    index = idx
                    break
        item, _ = remaining.pop(index)
        selected.append(item)
        if not remaining:
            break
    return selected
