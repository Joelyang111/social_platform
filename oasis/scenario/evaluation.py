"""Compatibility exports for scenario evaluation modules."""

from oasis.scenario.kol_reaction_fidelity import (
    KOLReactionFidelityConfig,
    evaluate_kol_reaction_fidelity,
    fetch_latest_kol_reaction_fidelity,
)
from oasis.scenario.personality_stability import (
    PersonalityStabilityConfig,
    evaluate_personality_stability,
    fetch_latest_personality_stability,
)
from oasis.scenario.topic_heat_curve import (
    TopicHeatCurveConfig,
    evaluate_topic_heat_curve,
    fetch_latest_topic_heat_curve,
)
from oasis.scenario.temporal_statement_matching import (
    TemporalStatementMatchingConfig,
    evaluate_temporal_statement_matching,
    fetch_latest_temporal_statement_matching,
)

__all__ = [
    "KOLReactionFidelityConfig",
    "PersonalityStabilityConfig",
    "TemporalStatementMatchingConfig",
    "TopicHeatCurveConfig",
    "evaluate_kol_reaction_fidelity",
    "evaluate_personality_stability",
    "evaluate_temporal_statement_matching",
    "evaluate_topic_heat_curve",
    "fetch_latest_kol_reaction_fidelity",
    "fetch_latest_personality_stability",
    "fetch_latest_temporal_statement_matching",
    "fetch_latest_topic_heat_curve",
]
