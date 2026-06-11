"""
consolidator.py
记忆整合模块：负责每日记忆衰减与每周记忆升华（episodic → semantic）。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, List, Optional

import numpy as np
from sklearn.cluster import DBSCAN

from app.llm import deepseek_chat

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models import AgentGoal, Memory, MemoryEdge, PersonalitySnapshot

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置常量
# ---------------------------------------------------------------------------
DAILY_DECAY_FACTOR = 0.95          # 每日衰减乘数
FORGET_THRESHOLD = 0.15            # 低于此权重标记为遗忘
WEEKLY_DECAY_BOOST = 1.5           # 被抽象后的 episodic 记忆衰减加速
DUPLICATE_SIM_THRESHOLD = 0.97     # 余弦相似度高于此视为重复
SEMANTIC_TEMPERATURE = 0.3         # 抽象生成温度

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    dot = float(np.dot(a_arr, b_arr))
    norm = float(np.linalg.norm(a_arr) * np.linalg.norm(b_arr))
    return dot / norm if norm > 1e-12 else 0.0


def _build_abstraction_prompt(cluster_memories: List[Memory]) -> str:
    """为 LLM 构造 episodic → semantic 的抽象提示。"""
    episodes = "\n".join(
        f"- [{m.created_at.strftime('%Y-%m-%d %H:%M')}] {m.content}"
        for m in cluster_memories
    )
    return (
        "你将收到一组智能体最近的经历（episodic memories）。"
        "请从中提炼出一条高层次的语义记忆（semantic memory），"
        "要求：1）保留核心经验与模式；2）去除具体时间地点等细节；3）语言简洁（1-2句话）。\n\n"
        f"经历列表：\n{episodes}\n\n"
        "请以 JSON 输出：{\"summary\": \"...\", \"keywords\": [\"...\"]}"
    )


def _invoke_deepseek(prompt: str, temperature: float = SEMANTIC_TEMPERATURE) -> dict:
    """调用 DeepSeek API，返回解析后的 JSON 字典。"""
    raw = deepseek_chat(
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    text = raw.get("content", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 容错：尝试提取第一个 JSON 块
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])
        return {"summary": text.strip(), "keywords": []}


# ---------------------------------------------------------------------------
# 每日整合
# ---------------------------------------------------------------------------

def daily(agent_id: str, db: Session) -> dict:
    """
    每日记忆维护：
    1. 对所有活跃记忆应用指数衰减。
    2. 将低于阈值的记忆标记为遗忘（forgotten）。
    """
    logger.info("[consolidator.daily] agent_id=%s", agent_id)

    # 1. 应用衰减
    memories: List[Memory] = (
        db.query(Memory)
        .filter(Memory.agent_id == agent_id, Memory.forgotten_at.is_(None))
        .all()
    )
    for m in memories:
        m.weight *= DAILY_DECAY_FACTOR
        if m.decay_rate:
            m.weight *= (1.0 - m.decay_rate)
        if m.weight < FORGET_THRESHOLD:
            m.forgotten_at = datetime.utcnow()
            logger.debug("Marked memory %s as forgotten (weight=%.3f)", m.id, m.weight)

    db.commit()

    forgotten_count = sum(1 for m in memories if m.forgotten_at is not None)
    return {
        "agent_id": agent_id,
        "run_at": datetime.utcnow().isoformat(),
        "memories_processed": len(memories),
        "forgotten_count": forgotten_count,
    }


# ---------------------------------------------------------------------------
# 每周整合
# ---------------------------------------------------------------------------

def weekly(agent_id: str, db: Session) -> dict:
    """
    每周记忆升华与系统维护：
    1. 取最近 7 天的 episodic memories。
    2. 基于 embedding 聚类。
    3. 对每个 cluster 调用 LLM 抽象为 semantic memory。
    4. 建立 generalizes 边（semantic → episodic）。
    5. 原始 episodic 增大 decay_rate。
    6. 删除低价值重复记忆。
    7. 人格指标更新。
    8. 目标漂移报告。
    """
    logger.info("[consolidator.weekly] agent_id=%s", agent_id)
    now = datetime.utcnow()
    week_ago = now - timedelta(days=7)

    # 1. 拉取最近 7 天 episodic 记忆
    episodic_memories: List[Memory] = (
        db.query(Memory)
        .filter(
            Memory.agent_id == agent_id,
            Memory.memory_type == "episodic",
            Memory.created_at >= week_ago,
            Memory.forgotten_at.is_(None),
        )
        .all()
    )

    if not episodic_memories:
        logger.info("No episodic memories in the last 7 days.")
        return _weekly_empty_result(agent_id, now)

    # 2. Embedding 聚类（DBSCAN，eps 动态调整）
    embeddings = np.array([m.embedding for m in episodic_memories])
    # 自动估计 eps：取最近邻距离的中位数
    eps = _estimate_eps(embeddings)
    clustering = DBSCAN(eps=eps, min_samples=2, metric="cosine").fit(embeddings)
    labels = clustering.labels_.tolist()

    clusters: dict[int, List[Memory]] = {}
    noise: List[Memory] = []
    for mem, lbl in zip(episodic_memories, labels):
        if lbl == -1:
            noise.append(mem)
        else:
            clusters.setdefault(lbl, []).append(mem)

    # 3. 对每个 cluster 抽象为 semantic memory
    semantic_created = 0
    for cluster_id, mems in clusters.items():
        if len(mems) < 2:
            continue
        prompt = _build_abstraction_prompt(mems)
        result = _invoke_deepseek(prompt)
        summary = result.get("summary", "")
        keywords = result.get("keywords", [])

        # 写入 semantic memory（embedding 取均值）
        semantic_embedding = np.mean([m.embedding for m in mems], axis=0).tolist()
        semantic: Memory = Memory(
            agent_id=agent_id,
            memory_type="semantic",
            content=summary,
            keywords=keywords,
            embedding=semantic_embedding,
            weight=0.8,                       # 新生成 semantic 赋予较高初始权重
            decay_rate=0.01,                  # semantic 衰减慢
            created_at=now,
        )
        db.add(semantic)
        db.flush()  # 获取 semantic.id

        # 4. 建立 generalizes 边
        for m in mems:
            edge = MemoryEdge(
                source_id=semantic.id,
                target_id=m.id,
                relation="generalizes",
                created_at=now,
            )
            db.add(edge)

            # 5. 原始 episodic 增大 decay_rate
            m.decay_rate = min(0.5, (m.decay_rate or 0.05) * WEEKLY_DECAY_BOOST)

        semantic_created += 1

    # 6. 删除低价值重复记忆（去重）
    duplicates_removed = _remove_duplicate_memories(episodic_memories, db)

    # 7. 人格指标更新（基于本周高频关键词与情感极性）
    personality_delta = _update_personality(agent_id, episodic_memories, db)

    # 8. 目标漂移报告
    drift_report = _generate_drift_report(agent_id, db)

    db.commit()

    return {
        "agent_id": agent_id,
        "run_at": now.isoformat(),
        "episodic_total": len(episodic_memories),
        "clusters_found": len(clusters),
        "semantic_created": semantic_created,
        "duplicates_removed": duplicates_removed,
        "noise_count": len(noise),
        "personality_delta": personality_delta,
        "drift_report": drift_report,
    }


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------

def _estimate_eps(embeddings: np.ndarray) -> float:
    """基于最近邻距离中位数估计 DBSCAN eps。"""
    from sklearn.neighbors import NearestNeighbors
    if len(embeddings) < 3:
        return 0.3
    neigh = NearestNeighbors(n_neighbors=2, metric="cosine")
    neigh.fit(embeddings)
    distances, _ = neigh.kneighbors(embeddings)
    sorted_dist = np.sort(distances[:, 1])
    return float(np.median(sorted_dist)) * 1.2


def _remove_duplicate_memories(memories: List[Memory], db: Session) -> int:
    """基于 embedding 余弦相似度删除低价值重复记忆。"""
    removed = 0
    # 按权重升序，优先删除低价值记忆
    sorted_mems = sorted(memories, key=lambda m: m.weight)
    for i in range(len(sorted_mems)):
        mi = sorted_mems[i]
        if mi.id is None:
            continue
        for j in range(i + 1, len(sorted_mems)):
            mj = sorted_mems[j]
            if mj.id is None:
                continue
            sim = _cosine_similarity(mi.embedding, mj.embedding)
            if sim >= DUPLICATE_SIM_THRESHOLD:
                db.delete(mi)
                mi.id = None  # 标记已处理
                removed += 1
                break
    return removed


def _update_personality(
    agent_id: str,
    memories: List[Memory],
    db: Session,
) -> dict:
    """
    基于本周记忆更新人格指标。
    假设 PersonalitySnapshot 存储 OCEAN 五维 + 最近情感均值。
    """
    if not memories:
        return {}

    # 简单启发式：统计关键词频率映射到 OCEAN 维度
    # 实际项目中可调用情感分析模型
    dimension_keywords = {
        "openness": {"创意", "探索", "新奇", "艺术", "想象"},
        "conscientiousness": {"计划", "组织", "纪律", "责任", "按时"},
        "extraversion": {"社交", "活跃", "外向", "热情", "领导"},
        "agreeableness": {"合作", "信任", "利他", "谦虚", "同情"},
        "neuroticism": {"焦虑", "压力", "情绪", "担心", "紧张"},
    }

    counts = {dim: 0 for dim in dimension_keywords}
    for m in memories:
        content = m.content or ""
        for dim, kws in dimension_keywords.items():
            counts[dim] += sum(1 for kw in kws if kw in content)

    total = sum(counts.values()) or 1
    deltas = {dim: round(counts[dim] / total, 3) for dim in counts}

    snapshot = PersonalitySnapshot(
        agent_id=agent_id,
        recorded_at=datetime.utcnow(),
        ocean_openness=deltas["openness"],
        ocean_conscientiousness=deltas["conscientiousness"],
        ocean_extraversion=deltas["extraversion"],
        ocean_agreeableness=deltas["agreeableness"],
        ocean_neuroticism=deltas["neuroticism"],
        raw_delta=deltas,
    )
    db.add(snapshot)
    return deltas


def _generate_drift_report(agent_id: str, db: Session) -> dict:
    """
    检查最近 7 天与上一周的目标差异，生成漂移报告。
    """
    now = datetime.utcnow()
    this_week_start = now - timedelta(days=7)
    last_week_start = now - timedelta(days=14)

    this_goals: List[AgentGoal] = (
        db.query(AgentGoal)
        .filter(
            AgentGoal.agent_id == agent_id,
            AgentGoal.created_at >= this_week_start,
        )
        .all()
    )
    last_goals: List[AgentGoal] = (
        db.query(AgentGoal)
        .filter(
            AgentGoal.agent_id == agent_id,
            AgentGoal.created_at >= last_week_start,
            AgentGoal.created_at < this_week_start,
        )
        .all()
    )

    this_descriptions = {g.description for g in this_goals}
    last_descriptions = {g.description for g in last_goals}

    new_goals = list(this_descriptions - last_descriptions)
    abandoned_goals = list(last_descriptions - this_descriptions)

    return {
        "period": f"{last_week_start.date()} ~ {now.date()}",
        "new_goals_count": len(new_goals),
        "abandoned_goals_count": len(abandoned_goals),
        "new_goals": new_goals[:5],
        "abandoned_goals": abandoned_goals[:5],
        "drift_score": round(
            (len(new_goals) + len(abandoned_goals))
            / max(len(this_descriptions | last_descriptions), 1),
            3,
        ),
    }


def _weekly_empty_result(agent_id: str, now: datetime) -> dict:
    return {
        "agent_id": agent_id,
        "run_at": now.isoformat(),
        "episodic_total": 0,
        "clusters_found": 0,
        "semantic_created": 0,
        "duplicates_removed": 0,
        "noise_count": 0,
        "personality_delta": {},
        "drift_report": {},
    }
