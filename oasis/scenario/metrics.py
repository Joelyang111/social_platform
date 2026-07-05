from __future__ import annotations

from collections import Counter
from typing import Iterable

from oasis.scenario.agent_params import AgentRole
from oasis.social_platform.platform import Platform


def collect_step_metrics(
    platform: Platform,
    step: int,
    simulated_time: str,
    active_agent_ids: Iterable[int],
    controlled_events: int,
    llm_agents: int,
) -> dict:
    cursor = platform.db_cursor

    totals = {
        "total_posts": _count(cursor, "post"),
        "total_comments": _count(cursor, "comment"),
        "total_likes": _count(cursor, "'like'"),
        "total_dislikes": _count(cursor, "'dislike'"),
    }
    totals["total_reposts"] = _scalar(
        cursor,
        "SELECT COUNT(*) FROM post WHERE original_post_id IS NOT NULL",
    )

    role_counts = _post_counts_by_role(cursor)
    actions = _actions_for_step(cursor, step)

    return {
        "step": step,
        "simulated_time": simulated_time,
        "active_agents": len(set(active_agent_ids)),
        "controlled_events": controlled_events,
        "llm_agents": llm_agents,
        **totals,
        "kol_posts": role_counts.get(AgentRole.KOL.value, 0),
        "ordinary_posts": role_counts.get(AgentRole.ORDINARY.value, 0),
        "news_posts": role_counts.get(AgentRole.NEWS_SOURCE.value, 0),
        "actions": dict(actions),
    }


def _count(cursor, table: str) -> int:
    return _scalar(cursor, f"SELECT COUNT(*) FROM {table}")


def _scalar(cursor, query: str, args: tuple = ()) -> int:
    cursor.execute(query, args)
    row = cursor.fetchone()
    return int(row[0] if row else 0)


def _post_counts_by_role(cursor) -> dict[str, int]:
    cursor.execute(
        """
        SELECT COALESCE(profile.role, 'ordinary') AS role, COUNT(post.post_id)
        FROM post
        LEFT JOIN scenario_agent_profile AS profile
            ON post.user_id = profile.agent_id
        GROUP BY role
        """
    )
    return {role: int(count) for role, count in cursor.fetchall()}


def _actions_for_step(cursor, step: int) -> Counter:
    cursor.execute(
        "SELECT action, COUNT(*) FROM trace WHERE created_at = ? GROUP BY action",
        (str(step),),
    )
    return Counter({action: int(count) for action, count in cursor.fetchall()})
