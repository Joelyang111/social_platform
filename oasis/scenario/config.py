from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from oasis.social_platform.typing import ActionType, DefaultPlatformType


class ScenarioEventType(Enum):
    NEWS_EVENT = "news_event"
    NODE_CONTROL = "node_control"


def _parse_datetime(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def _event_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


@dataclass
class ScenarioSimulationConfig:
    total_steps: int = 10
    step_minutes: int = 10
    start_time: str = "2026-01-01T00:00:00"
    platform: str = DefaultPlatformType.TWITTER.value
    recsys_type: str = "random"
    max_llm_agents_per_step: int = 3
    llm_concurrency: int = 128
    news_exposure_ratio: float = 0.3
    random_seed: int | None = 42

    @property
    def start_datetime(self) -> datetime:
        return _parse_datetime(self.start_time) or datetime.now()

    @property
    def platform_type(self) -> DefaultPlatformType:
        return DefaultPlatformType(self.platform)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ScenarioSimulationConfig":
        return cls(**(data or {}))


@dataclass
class KOLConfig:
    ratio: float = 0.15
    min_followers: int = 10000
    max_followers: int = 100000
    active_multiplier: float = 2.0
    exposure_multiplier: float = 1.5
    post_tendency: float = 1.5
    prompt_note: str = (
        "You are an influential account with many followers. Your posts may "
        "shape what other users notice and discuss."
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "KOLConfig":
        return cls(**(data or {}))


@dataclass
class ScenarioAudienceConfig:
    enabled: bool = False
    kol_profile_path: str | None = None
    kol_count: int | None = None
    ordinary_count: int = 0
    generated_user_source: str = "oasis_reddit_generator"
    generated_user_seed: int | None = None
    generator_max_workers: int | None = 4

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
    ) -> "ScenarioAudienceConfig":
        if not data:
            return cls()
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "kol_profile_path": self.kol_profile_path,
            "kol_count": self.kol_count,
            "ordinary_count": self.ordinary_count,
            "generated_user_source": self.generated_user_source,
            "generated_user_seed": self.generated_user_seed,
            "generator_max_workers": self.generator_max_workers,
        }


@dataclass
class ScenarioEvent:
    event_id: str
    event_type: ScenarioEventType
    step: int | None = None
    time: str | None = None
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def normalized_step(self) -> int | None:
        return self.step

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "type": self.event_type.value,
            "step": self.step,
            "time": self.time,
            "content": self.content,
            "metadata": self.metadata,
        }


@dataclass
class NewsEvent(ScenarioEvent):
    def __init__(
        self,
        content: str,
        event_id: str | None = None,
        step: int | None = None,
        time: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        super().__init__(
            event_id=event_id or _event_id("news"),
            event_type=ScenarioEventType.NEWS_EVENT,
            step=step,
            time=time,
            content=content,
            metadata=metadata or {},
        )


@dataclass
class NodeControlEvent(ScenarioEvent):
    agent_id: int = 0
    action_type: str = ActionType.CREATE_POST.value
    args: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        agent_id: int,
        action_type: str,
        args: dict[str, Any] | None = None,
        event_id: str | None = None,
        step: int | None = None,
        time: str | None = None,
        content: str = "",
        metadata: dict[str, Any] | None = None,
    ):
        super().__init__(
            event_id=event_id or _event_id("control"),
            event_type=ScenarioEventType.NODE_CONTROL,
            step=step,
            time=time,
            content=content,
            metadata=metadata or {},
        )
        self.agent_id = int(agent_id)
        self.action_type = action_type
        self.args = args or {}

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "agent_id": self.agent_id,
            "action_type": self.action_type,
            "args": self.args,
        })
        return data


def event_from_dict(data: dict[str, Any]) -> ScenarioEvent:
    event_type = ScenarioEventType(data.get("type", ScenarioEventType.NEWS_EVENT.value))
    common = {
        "event_id": data.get("event_id") or data.get("id"),
        "step": data.get("step"),
        "time": data.get("time"),
        "content": data.get("content", ""),
        "metadata": data.get("metadata", {}),
    }
    if event_type == ScenarioEventType.NEWS_EVENT:
        return NewsEvent(**common)
    return NodeControlEvent(
        agent_id=data["agent_id"],
        action_type=data.get("action_type", ActionType.CREATE_POST.value),
        args=data.get("args", {}),
        **common,
    )


@dataclass
class ScenarioConfig:
    name: str = "oasis_scenario"
    database_path: str = "./data/scenario_simulation.db"
    profile_path: str = "./data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv"
    simulation: ScenarioSimulationConfig = field(
        default_factory=ScenarioSimulationConfig
    )
    kol: KOLConfig = field(default_factory=KOLConfig)
    audience: ScenarioAudienceConfig = field(default_factory=ScenarioAudienceConfig)
    events: list[ScenarioEvent] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenarioConfig":
        return cls(
            name=data.get("name", "oasis_scenario"),
            database_path=data.get("database_path", "./data/scenario_simulation.db"),
            profile_path=data.get(
                "profile_path",
                "./data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv",
            ),
            simulation=ScenarioSimulationConfig.from_dict(data.get("simulation")),
            kol=KOLConfig.from_dict(data.get("kol")),
            audience=ScenarioAudienceConfig.from_dict(data.get("audience")),
            events=[event_from_dict(evt) for evt in data.get("events", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "database_path": self.database_path,
            "profile_path": self.profile_path,
            "simulation": {
                "total_steps": self.simulation.total_steps,
                "step_minutes": self.simulation.step_minutes,
                "start_time": self.simulation.start_time,
                "platform": self.simulation.platform,
                "recsys_type": self.simulation.recsys_type,
                "max_llm_agents_per_step": self.simulation.max_llm_agents_per_step,
                "llm_concurrency": self.simulation.llm_concurrency,
                "news_exposure_ratio": self.simulation.news_exposure_ratio,
                "random_seed": self.simulation.random_seed,
            },
            "kol": {
                "ratio": self.kol.ratio,
                "min_followers": self.kol.min_followers,
                "max_followers": self.kol.max_followers,
                "active_multiplier": self.kol.active_multiplier,
                "exposure_multiplier": self.kol.exposure_multiplier,
                "post_tendency": self.kol.post_tendency,
                "prompt_note": self.kol.prompt_note,
            },
            "audience": self.audience.to_dict(),
            "events": [evt.to_dict() for evt in self.events],
        }
