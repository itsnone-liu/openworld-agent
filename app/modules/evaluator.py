"""
evaluator.py
评估模块：提供目标、记忆、人格、漂移等维度的量化指标与历史曲线。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models import AgentGoal, Memory, PersonalitySnapshot

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. 目标指标
# ---------------------------------------------------------------------------

def get_goal_metrics(agent_id: str, db: Session) -> dict:
    """
    返回目标相关指标：
    - 目标总数、平均寿命（天）、完成率、放弃原因分布。
    """
    goals: List[AgentGoal] = (
        db.query(AgentGoal)
        .filter(AgentGoal.agent_id == agent_id)
        .all()
    )

    total = len(goals)
    if total == 0:
        return {
            "agent_id": agent_id,
            "total_goals": 0,
            "avg_lifespan_days": 0.0,
            "completion_rate": 0.0,
            "abandonment_reasons": {},
        }

    completed = [g for g in goals if g.status == "completed"]
    abandoned = [g for g in goals if g.status == "abandoned"]

    # 寿命：从创建到完成/放弃/现在的天数
    lifespans = []
    for g in goals:
        end = g.completed_at or g.abandoned_at or datetime.utcnow()
        start = g.created_at or end
        lifespans.append((end - start).total_seconds() / 86400.0)
    avg_lifespan = sum(lifespans) / len(lifespans)

    # 放弃原因分布
    reasons: Dict[str, int] = {}
    for g in abandoned:
        reason = g.abandon_reason or "unknown"
        reasons[reason] = reasons.get(reason, 0) + 1

    return {
        "agent_id": agent_id,
        "total_goals": total,
        "avg_lifespan_days": round(avg_lifespan, 2),
        "completion_rate": round(len(completed) / total, 3),
        "abandoned_rate": round(len(abandoned) / total, 3),
        "abandonment_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 2. 记忆指标
# ---------------------------------------------------------------------------

def get_memory_metrics(agent_id: str, db: Session) -> dict:
    """
    返回记忆系统指标：
    - 记忆总量（按类型分布）
    - 压缩率（semantic / total）
    - 召回命中率（基于最近查询日志，若存在）
    """
    memories: List[Memory] = (
        db.query(Memory)
        .filter(Memory.agent_id == agent_id)
        .all()
    )

    total = len(memories)
    if total == 0:
        return {
            "agent_id": agent_id,
            "total_memories": 0,
            "type_distribution": {},
            "compression_rate": 0.0,
            "recall_hit_rate": 0.0,
        }

    type_distribution: Dict[str, int] = {}
    for m in memories:
        t = m.memory_type or "unknown"
        type_distribution[t] = type_distribution.get(t, 0) + 1

    semantic_count = type_distribution.get("semantic", 0)
    compression_rate = semantic_count / total

    # 召回命中率：假设 RecallLog 表记录了每次查询与返回的记忆
    # 若项目未建该表，则降级为基于遗忘率的反向估计
    recall_hit_rate = _estimate_recall_hit_rate(agent_id, db)

    return {
        "agent_id": agent_id,
        "total_memories": total,
        "type_distribution": type_distribution,
        "compression_rate": round(compression_rate, 3),
        "recall_hit_rate": round(recall_hit_rate, 3),
    }


def _estimate_recall_hit_rate(agent_id: str, db: Session) -> float:
    """
    如果存在 recall_log 表则直接统计；否则用活跃记忆比例反向估计。
    """
    try:
        from app.models import RecallLog
        logs = (
            db.query(RecallLog)
            .filter(RecallLog.agent_id == agent_id)
            .order_by(RecallLog.created_at.desc())
            .limit(100)
            .all()
        )
        if not logs:
            raise ImportError
        hits = sum(1 for log in logs if log.relevant)
        return hits / len(logs)
    except Exception:
        # 降级：活跃记忆占比
        total = db.query(Memory).filter(Memory.agent_id == agent_id).count()
        active = (
            db.query(Memory)
            .filter(
                Memory.agent_id == agent_id,
                Memory.forgotten_at.is_(None),
            )
            .count()
        )
        return active / total if total else 0.0


# ---------------------------------------------------------------------------
# 3. 人格变化曲线
# ---------------------------------------------------------------------------

def get_personality_history(
    agent_id: str,
    db: Session,
    days: int = 30,
) -> dict:
    """
    返回最近 N 天的人格快照序列，用于绘制 OCEAN 五维变化曲线。
    """
    since = datetime.utcnow() - timedelta(days=days)
    snapshots: List[PersonalitySnapshot] = (
        db.query(PersonalitySnapshot)
        .filter(
            PersonalitySnapshot.agent_id == agent_id,
            PersonalitySnapshot.recorded_at >= since,
        )
        .order_by(PersonalitySnapshot.recorded_at.asc())
        .all()
    )

    if not snapshots:
        return {
            "agent_id": agent_id,
            "period_days": days,
            "points": [],
            "latest": {},
        }

    points = []
    for s in snapshots:
        points.append({
            "t": s.recorded_at.isoformat(),
            "openness": getattr(s, "ocean_openness", 0.0),
            "conscientiousness": getattr(s, "ocean_conscientiousness", 0.0),
            "extraversion": getattr(s, "ocean_extraversion", 0.0),
            "agreeableness": getattr(s, "ocean_agreeableness", 0.0),
            "neuroticism": getattr(s, "ocean_neuroticism", 0.0),
        })

    latest = points[-1] if points else {}
    return {
        "agent_id": agent_id,
        "period_days": days,
        "points": points,
        "latest": latest,
    }


# ---------------------------------------------------------------------------
# 4. 目标漂移分析
# ---------------------------------------------------------------------------

def get_drift_report(
    agent_id: str,
    db: Session,
    window_days: int = 14,
) -> dict:
    """
    分析最近 window_days 的目标漂移情况：
    - 目标主题转移（关键词重叠率）
    - 完成/放弃模式变化
    - 动态稳定性评分
    """
    now = datetime.utcnow()
    window_start = now - timedelta(days=window_days)
    mid_point = now - timedelta(days=window_days // 2)

    goals: List[AgentGoal] = (
        db.query(AgentGoal)
        .filter(
            AgentGoal.agent_id == agent_id,
            AgentGoal.created_at >= window_start,
        )
        .all()
    )

    if not goals:
        return {
            "agent_id": agent_id,
            "window_days": window_days,
            "drift_index": 0.0,
            "stability_score": 1.0,
            "theme_shift": {},
            "status_shift": {},
        }

    early_goals = [g for g in goals if g.created_at < mid_point]
    late_goals = [g for g in goals if g.created_at >= mid_point]

    # 主题重叠率：基于 description 关键词（简单分词）
    early_keywords = _extract_keywords([g.description for g in early_goals if g.description])
    late_keywords = _extract_keywords([g.description for g in late_goals if g.description])

    overlap = early_keywords & late_keywords
    union = early_keywords | late_keywords
    jaccard = len(overlap) / len(union) if union else 1.0
    theme_shift = {
        "jaccard_similarity": round(jaccard, 3),
        "early_themes": list(early_keywords)[:10],
        "late_themes": list(late_keywords)[:10],
    }

    # 状态转移矩阵（早期 vs 晚期）
    def status_dist(goal_list: List[AgentGoal]) -> Dict[str, int]:
        dist: Dict[str, int] = {}
        for g in goal_list:
            s = g.status or "unknown"
            dist[s] = dist.get(s, 0) + 1
        return dist

    early_status = status_dist(early_goals)
    late_status = status_dist(late_goals)

    status_shift = {
        "early": early_status,
        "late": late_status,
    }

    # 漂移指数：1 - Jaccard，加上完成率差异
    early_completion = _completion_rate(early_goals)
    late_completion = _completion_rate(late_goals)
    completion_diff = abs(early_completion - late_completion)

    drift_index = (1.0 - jaccard) * 0.6 + completion_diff * 0.4
    stability_score = max(0.0, 1.0 - drift_index)

    return {
        "agent_id": agent_id,
        "window_days": window_days,
        "drift_index": round(drift_index, 3),
        "stability_score": round(stability_score, 3),
        "theme_shift": theme_shift,
        "status_shift": status_shift,
        "early_completion_rate": round(early_completion, 3),
        "late_completion_rate": round(late_completion, 3),
    }


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _extract_keywords(texts: List[str]) -> set:
    """简单中文/英文分词提取关键词。"""
    import re
    keywords = set()
    for text in texts:
        # 英文单词
        keywords.update(re.findall(r"[a-zA-Z]{3,}", text.lower()))
        # 中文连续字符（粗略）
        keywords.update(re.findall(r"[\u4e00-\u9fa5]{2,}", text))
    return keywords


def _completion_rate(goals: List[AgentGoal]) -> float:
    if not goals:
        return 0.0
    completed = sum(1 for g in goals if g.status == "completed")
    return completed / len(goals)
