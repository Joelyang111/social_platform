from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from generator.reddit.user_generate import generate_user_data
from oasis.scenario.agent_params import AgentRole
from oasis.scenario.config import ScenarioConfig
from oasis.social_agent.agent import SocialAgent
from oasis.social_agent.agent_graph import AgentGraph
from oasis.social_platform.config import UserInfo
from oasis.social_platform.typing import ActionType


@dataclass
class ScenarioAudience:
    agent_graph: AgentGraph
    role_by_agent_id: dict[int, AgentRole]

    @property
    def kol_agent_ids(self) -> set[int]:
        return {
            agent_id
            for agent_id, role in self.role_by_agent_id.items()
            if role == AgentRole.KOL
        }


async def build_audience_agent_graph(
    config: ScenarioConfig,
    model=None,
    available_actions: list[ActionType] | None = None,
) -> ScenarioAudience:
    """Build the scenario audience from KOL CSV plus generated users."""
    audience = config.audience
    kol_path = audience.kol_profile_path or config.profile_path
    rng = random.Random(
        audience.generated_user_seed
        if audience.generated_user_seed is not None
        else config.simulation.random_seed
    )

    kol_rows = _select_kol_rows(kol_path, audience.kol_count, rng)
    ordinary_profiles = await _generate_ordinary_profiles(config)

    agent_graph = AgentGraph()
    role_by_agent_id: dict[int, AgentRole] = {}
    next_agent_id = 0

    for row in kol_rows:
        agent = _agent_from_kol_row(
            next_agent_id,
            row,
            model=model,
            agent_graph=agent_graph,
            available_actions=available_actions,
        )
        agent_graph.add_agent(agent)
        role_by_agent_id[next_agent_id] = AgentRole.KOL
        next_agent_id += 1

    for profile in ordinary_profiles:
        agent = _agent_from_generated_profile(
            next_agent_id,
            profile,
            model=model,
            agent_graph=agent_graph,
            available_actions=available_actions,
        )
        agent_graph.add_agent(agent)
        role_by_agent_id[next_agent_id] = AgentRole.ORDINARY
        next_agent_id += 1

    return ScenarioAudience(
        agent_graph=agent_graph,
        role_by_agent_id=role_by_agent_id,
    )


def _select_kol_rows(
    profile_path: str,
    kol_count: int | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    rows = load_profile_rows(profile_path)
    if kol_count is None:
        selected_count = len(rows)
    else:
        selected_count = max(0, min(kol_count, len(rows)))
    if selected_count == len(rows):
        selected = rows
    else:
        selected = rng.sample(rows, selected_count)
    return selected


def load_profile_rows(profile_path: str) -> list[dict[str, Any]]:
    path = Path(profile_path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            for key in ("users", "profiles", "data"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError(
                f"Unsupported JSON profile format in {profile_path!r}: "
                "expected a list of user objects."
            )
        return [dict(item) for item in data]
    return pd.read_csv(profile_path).reset_index(drop=True).to_dict("records")


async def _generate_ordinary_profiles(
    config: ScenarioConfig,
) -> list[dict[str, Any]]:
    audience = config.audience
    ordinary_count = max(0, audience.ordinary_count)
    if ordinary_count == 0:
        return []
    if audience.generated_user_source != "oasis_reddit_generator":
        raise ValueError(
            "Unsupported generated_user_source: "
            f"{audience.generated_user_source!r}."
        )
    seed = (
        audience.generated_user_seed
        if audience.generated_user_seed is not None
        else config.simulation.random_seed
    )
    max_workers = audience.generator_max_workers
    if max_workers is not None:
        max_workers = max(1, int(max_workers))
    return await asyncio.to_thread(
        generate_user_data,
        ordinary_count,
        seed=seed,
        max_workers=max_workers,
    )


def _agent_from_kol_row(
    agent_id: int,
    row: dict[str, Any],
    model,
    agent_graph: AgentGraph,
    available_actions: list[ActionType] | None,
) -> SocialAgent:
    user_name = str(row.get("username") or row.get("user_name") or f"kol_{agent_id}")
    name = str(row.get("name") or row.get("realname") or user_name)
    description = str(row.get("description") or row.get("bio") or "")
    user_profile = str(row.get("user_char") or row.get("persona") or description)
    source = "kol_profile_json" if "persona" in row else "kol_profile_csv"
    profile = {
        "nodes": [],
        "edges": [],
        "other_info": {
            "user_profile": user_profile,
            "agent_type": AgentRole.KOL.value,
            "source": source,
            "mbti": row.get("mbti"),
            "gender": row.get("gender"),
            "age": row.get("age"),
            "country": row.get("country"),
            "profession": row.get("profession"),
            "interested_topics": row.get("interested_topics"),
        },
    }
    return _make_agent(
        agent_id,
        user_name=user_name,
        name=name,
        description=description,
        profile=profile,
        model=model,
        agent_graph=agent_graph,
        available_actions=available_actions,
    )


def _agent_from_generated_profile(
    agent_id: int,
    profile_data: dict[str, Any],
    model,
    agent_graph: AgentGraph,
    available_actions: list[ActionType] | None,
) -> SocialAgent:
    user_name = str(profile_data.get("username") or f"generated_{agent_id}")
    name = str(profile_data.get("realname") or profile_data.get("name") or user_name)
    description = str(profile_data.get("bio") or "")
    user_profile = str(profile_data.get("persona") or description)
    profile = {
        "nodes": [],
        "edges": [],
        "other_info": {
            "user_profile": user_profile,
            "agent_type": AgentRole.ORDINARY.value,
            "source": "oasis_reddit_generator",
            "mbti": profile_data.get("mbti"),
            "gender": profile_data.get("gender"),
            "age": profile_data.get("age"),
            "country": profile_data.get("country"),
            "profession": profile_data.get("profession"),
            "interested_topics": profile_data.get("interested_topics"),
        },
    }
    return _make_agent(
        agent_id,
        user_name=user_name,
        name=name,
        description=description,
        profile=profile,
        model=model,
        agent_graph=agent_graph,
        available_actions=available_actions,
    )


def _make_agent(
    agent_id: int,
    user_name: str,
    name: str,
    description: str,
    profile: dict[str, Any],
    model,
    agent_graph: AgentGraph,
    available_actions: list[ActionType] | None,
) -> SocialAgent:
    user_info = UserInfo(
        user_name=user_name,
        name=name,
        description=description,
        profile=profile,
        recsys_type="twitter",
    )
    return SocialAgent(
        agent_id=agent_id,
        user_info=user_info,
        model=model,
        agent_graph=agent_graph,
        available_actions=available_actions,
    )
