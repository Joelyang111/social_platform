from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from oasis.scenario.config import KOLConfig
from oasis.social_agent.agent import SocialAgent
from oasis.social_agent.agent_graph import AgentGraph
from oasis.social_platform.config import UserInfo
from oasis.social_platform.typing import ActionType


class AgentRole(Enum):
    KOL = "kol"
    ORDINARY = "ordinary"
    NEWS_SOURCE = "news_source"


@dataclass
class ScenarioAgentParams:
    agent_id: int
    role: AgentRole
    active_multiplier: float = 1.0
    exposure_multiplier: float = 1.0
    post_tendency: float = 1.0
    followers_count: int = 0

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "role": self.role.value,
            "active_multiplier": self.active_multiplier,
            "exposure_multiplier": self.exposure_multiplier,
            "post_tendency": self.post_tendency,
            "followers_count": self.followers_count,
        }


def ensure_news_source_agent(
    agent_graph: AgentGraph,
    model=None,
    available_actions: Iterable[ActionType] | None = None,
) -> int:
    existing = [
        agent_id for agent_id, agent in agent_graph.get_agents()
        if getattr(agent, "oasis_scenario_role", None) == AgentRole.NEWS_SOURCE.value
        or agent.user_info.user_name == "news_source"
    ]
    if existing:
        return existing[0]

    next_id = max((agent_id for agent_id, _ in agent_graph.get_agents()), default=-1) + 1
    user_info = UserInfo(
        user_name="news_source",
        name="News Source",
        description="An automatic system account that publishes scenario news.",
        profile={
            "nodes": [],
            "edges": [],
            "other_info": {
                "user_profile": (
                    "Automatic scenario news source. It publishes factual "
                    "news-event posts and does not participate as an LLM user."
                )
            },
        },
        recsys_type="twitter",
        is_controllable=True,
    )
    agent = SocialAgent(
        agent_id=next_id,
        user_info=user_info,
        model=model,
        agent_graph=agent_graph,
        available_actions=list(available_actions or [ActionType.CREATE_POST]),
    )
    agent.oasis_scenario_role = AgentRole.NEWS_SOURCE.value
    agent.oasis_scenario_active_multiplier = 0.0
    agent_graph.add_agent(agent)
    return next_id


def apply_agent_roles(
    agent_graph: AgentGraph,
    kol_config: KOLConfig,
    random_seed: int | None = None,
    exclude_agent_ids: Iterable[int] | None = None,
    kol_agent_ids: Iterable[int] | None = None,
) -> dict[int, ScenarioAgentParams]:
    rng = random.Random(random_seed)
    excluded = set(exclude_agent_ids or [])
    candidates = [
        agent_id for agent_id, _ in agent_graph.get_agents()
        if agent_id not in excluded
    ]
    if not candidates:
        return {}

    if kol_agent_ids is None:
        kol_count = int(round(len(candidates) * kol_config.ratio))
        kol_count = max(0, min(kol_count, len(candidates)))
        kol_ids = set(rng.sample(candidates, kol_count)) if kol_count else set()
    else:
        kol_ids = set(kol_agent_ids) & set(candidates)

    result: dict[int, ScenarioAgentParams] = {}
    for agent_id, agent in agent_graph.get_agents():
        if agent_id in excluded:
            params = ScenarioAgentParams(
                agent_id=agent_id,
                role=AgentRole.NEWS_SOURCE,
                active_multiplier=0.0,
            )
        elif agent_id in kol_ids:
            followers = rng.randint(
                kol_config.min_followers,
                max(kol_config.min_followers, kol_config.max_followers),
            )
            params = ScenarioAgentParams(
                agent_id=agent_id,
                role=AgentRole.KOL,
                active_multiplier=kol_config.active_multiplier,
                exposure_multiplier=kol_config.exposure_multiplier,
                post_tendency=kol_config.post_tendency,
                followers_count=followers,
            )
            _append_system_note(agent, kol_config.prompt_note)
        else:
            params = ScenarioAgentParams(
                agent_id=agent_id,
                role=AgentRole.ORDINARY,
                active_multiplier=1.0,
                exposure_multiplier=1.0,
                post_tendency=1.0,
                followers_count=0,
            )

        _attach_params(agent, params)
        result[agent_id] = params
    return result


def _attach_params(agent: SocialAgent, params: ScenarioAgentParams) -> None:
    agent.oasis_scenario_role = params.role.value
    agent.oasis_scenario_active_multiplier = params.active_multiplier
    agent.oasis_scenario_exposure_multiplier = params.exposure_multiplier
    agent.oasis_scenario_post_tendency = params.post_tendency
    agent.oasis_scenario_followers_count = params.followers_count
    profile = agent.user_info.profile or {"other_info": {}}
    profile.setdefault("other_info", {})
    profile["other_info"]["agent_type"] = params.role.value
    profile["other_info"]["followers_count"] = params.followers_count
    agent.user_info.profile = profile


def _append_system_note(agent: SocialAgent, note: str) -> None:
    if not note:
        return
    marker = "# SCENARIO ROLE"
    if marker in agent.system_message.content:
        return
    content = f"{agent.system_message.content}\n\n{marker}\n{note}\n"
    try:
        agent._original_system_message = (
            agent._original_system_message.create_new_instance(content)
        )
        agent._system_message = agent.system_message.create_new_instance(content)
        agent.init_messages()
    except Exception:
        # CAMEL internals changed across versions; role metadata still remains
        # attached to the agent even if prompt augmentation is unavailable.
        return
