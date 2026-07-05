"""Scenario orchestration for OASIS simulations."""

from oasis.scenario.agent_params import (
    AgentRole,
    apply_agent_roles,
    ensure_news_source_agent,
)
from oasis.scenario.config import (
    KOLConfig,
    NodeControlEvent,
    NewsEvent,
    ScenarioAudienceConfig,
    ScenarioConfig,
    ScenarioEvent,
    ScenarioSimulationConfig,
)
from oasis.scenario.event_queue import ScenarioEventQueue
from oasis.scenario.evaluation import (
    KOLReactionFidelityConfig,
    PersonalityStabilityConfig,
    TemporalStatementMatchingConfig,
    TopicHeatCurveConfig,
    evaluate_kol_reaction_fidelity,
    evaluate_personality_stability,
    evaluate_temporal_statement_matching,
    evaluate_topic_heat_curve,
    fetch_latest_kol_reaction_fidelity,
    fetch_latest_personality_stability,
    fetch_latest_temporal_statement_matching,
    fetch_latest_topic_heat_curve,
)
from oasis.scenario.runner import ScenarioRunner, ScenarioStepResult

__all__ = [
    "AgentRole",
    "KOLConfig",
    "NodeControlEvent",
    "NewsEvent",
    "ScenarioAudienceConfig",
    "ScenarioConfig",
    "ScenarioEvent",
    "ScenarioEventQueue",
    "ScenarioRunner",
    "ScenarioSimulationConfig",
    "ScenarioStepResult",
    "KOLReactionFidelityConfig",
    "PersonalityStabilityConfig",
    "TemporalStatementMatchingConfig",
    "TopicHeatCurveConfig",
    "apply_agent_roles",
    "evaluate_kol_reaction_fidelity",
    "evaluate_personality_stability",
    "evaluate_temporal_statement_matching",
    "evaluate_topic_heat_curve",
    "fetch_latest_kol_reaction_fidelity",
    "fetch_latest_personality_stability",
    "fetch_latest_temporal_statement_matching",
    "fetch_latest_topic_heat_curve",
    "ensure_news_source_agent",
]
