"""memory.py — 记忆读写、检索与衰减模块

提供基于 DeepSeek API 的写入评估、embedding 生成、相似记忆自动建边、
综合评分检索以及重要性衰减功能。
"""

import hashlib
import json
import logging
import math
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import openai

from app.storage.repositories import MemoryRepository, MemoryEdgeRepository

logger = logging.getLogger(__name__)

DEEPSEEK_API_KEY = "sk-25ef0a58ce174aa8b1e5607a433bf2c2"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
EMBEDDING_DIM = 1536
SIMILARITY_THRESHOLD = 0.75

_client: Optional[openai.OpenAI] = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """基于文本哈希生成确定性 embedding（终极降级方案）。"""
    seed = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    rng = np.random.default_rng(seed)
    vec = rng.normal(0, 1, dim).astype(float)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def _get_embedding(text: str) -> List[float]:
    """获取文本 embedding。

    优先调用 DeepSeek v1/embeddings；若不可用则尝试通过 chat/completions
    请求模型返回向量 JSON；若均失败则回退到哈希 embedding。
    """
    client = _get_client()

    # 1) 尝试标准 embeddings 接口
    try:
        resp = client.embeddings.create(input=text, model="deepseek-chat")
        emb = resp.data[0].embedding
        if isinstance(emb, list) and len(emb) > 0:
            return emb
    except Exception as exc:
        logger.debug(f"DeepSeek embeddings endpoint unavailable: {exc}")

    # 2) 通过 chat/completions 请求模型生成向量
    system_prompt = (
        "You are an embedding generator. Given the user's text, output ONLY a JSON array "
        f"of exactly {EMBEDDING_DIM} floating-point numbers between -1 and 1 that semantically "
        "represent the text. Do not include any other text or explanation."
    )
    try:
        chat_resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            temperature=0,
            max_tokens=4096,
        )
        raw = chat_resp.choices[0].message.content.strip()
        # 清理可能的 markdown 代码块
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        emb = json.loads(raw)
        if not isinstance(emb, list):
            raise ValueError("Response is not a JSON array")
        if len(emb) < EMBEDDING_DIM:
            emb = emb + [0.0] * (EMBEDDING_DIM - len(emb))
        elif len(emb) > EMBEDDING_DIM:
            emb = emb[:EMBEDDING_DIM]
        return emb
    except Exception as exc:
        logger.warning(f"Chat embedding fallback failed: {exc}, using hash embedding")

    # 3) 终极降级：确定性哈希 embedding
    return _hash_embedding(text, EMBEDDING_DIM)


def _evaluate_importance_confidence(content: str) -> tuple[float, float]:
    """调用 DeepSeek Chat API 评估 importance 与 confidence，返回 (0~1, 0~1)。"""
    client = _get_client()
    system_prompt = (
        "You are a memory evaluation assistant. Given a piece of content, evaluate its "
        "importance (how significant/impactful it is) and confidence (how certain/trustworthy "
        "the information is). Return ONLY a JSON object in this exact format: "
        '{"importance": <float 0-1>, "confidence": <float 0-1>}. '
        "Do not include any other text."
    )
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            temperature=0,
            max_tokens=64,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        result = json.loads(raw)
        importance = float(result.get("importance", 0.5))
        confidence = float(result.get("confidence", 0.5))
    except Exception as exc:
        logger.warning(f"Failed to evaluate importance/confidence: {exc}, using defaults")
        importance, confidence = 0.5, 0.5

    importance = max(0.0, min(1.0, importance))
    confidence = max(0.0, min(1.0, confidence))
    return importance, confidence


def write_memory(
    agent_id: str,
    memory_type: str,
    content: str,
    source: Optional[str] = None,
    importance: Optional[float] = None,
    confidence: Optional[float] = None,
) -> str:
    """写入记忆，自动评估 importance/confidence、生成 embedding 并建立相似边。

    Args:
        agent_id: Agent 标识。
        memory_type: 记忆类型（working, episodic, semantic...）。
        content: 记忆正文。
        source: 来源标识（可选）。
        importance: 重要性（0~1）；为 None 时由 DeepSeek API 评估。
        confidence: 置信度（0~1）；为 None 时由 DeepSeek API 评估。

    Returns:
        新创建记忆的 memory_id（字符串）。
    """
    if importance is None or confidence is None:
        eval_imp, eval_conf = _evaluate_importance_confidence(content)
        if importance is None:
            importance = eval_imp
        if confidence is None:
            confidence = eval_conf

    embedding = _get_embedding(content)

    mem = MemoryRepository.create(
        agent_id=agent_id,
        memory_type=memory_type,
        content=content,
        source=source,
        importance=importance,
        confidence=confidence,
        embedding=embedding,
    )

    # 自动检查相似记忆并建立 memory_edges
    similar_rows = MemoryRepository.search_by_embedding(agent_id, embedding, top_k=20)
    for row in similar_rows:
        if str(row.id) == str(mem.id):
            continue
        sim = float(row.similarity or 0.0)
        if sim >= SIMILARITY_THRESHOLD:
            try:
                MemoryEdgeRepository.create(
                    source_id=mem.id,
                    target_id=row.id,
                    relation_type="similar_to",
                    strength=min(1.0, sim),
                    evidence=f"auto-similarity: {sim:.3f}",
                    agent_id=agent_id,
                )
            except Exception as exc:
                logger.warning(f"Failed to create memory edge {mem.id} -> {row.id}: {exc}")

    return str(mem.id)


def retrieve_memory(agent_id: str, query: str, top_k: int = 20) -> List[dict]:
    """检索记忆：向量相似 + 综合评分排序。

    评分公式:
        score = similarity*0.4 + importance*0.25 + recency_score*0.15 + self_relevance*0.2
        recency_score = max(0, 1 - days_ago/30)

    Args:
        agent_id: Agent 标识。
        query: 查询文本。
        top_k: 返回条数上限。

    Returns:
        按综合 score 降序排列的记忆 dict 列表。
    """
    embedding = _get_embedding(query)
    rows = MemoryRepository.search_by_embedding(agent_id, embedding, top_k=top_k)

    now = datetime.now(timezone.utc)
    self_keywords = ["i ", "me ", "my ", "myself", "i'm", "i am", "my own"]
    results: List[dict] = []

    for row in rows:
        similarity = float(row.similarity or 0.0)
        importance = float(row.importance or 0.0)

        ts = row.timestamp
        if ts is not None:
            days_ago = (now - ts).total_seconds() / 86400.0
            recency_score = max(0.0, 1.0 - days_ago / 30.0)
        else:
            recency_score = 0.0

        content_lower = (row.content or "").lower()
        self_relevance = 0.5 if any(kw in content_lower for kw in self_keywords) else 0.0

        score = similarity * 0.4 + importance * 0.25 + recency_score * 0.15 + self_relevance * 0.2

        results.append(
            {
                "memory_id": str(row.id),
                "agent_id": row.agent_id,
                "memory_type": row.memory_type,
                "content": row.content,
                "summary": row.summary,
                "source": row.source,
                "timestamp": ts.isoformat() if ts else None,
                "importance": importance,
                "confidence": float(row.confidence or 0.0),
                "similarity": similarity,
                "recency_score": recency_score,
                "self_relevance": self_relevance,
                "score": score,
                "is_active": row.is_active,
            }
        )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def apply_decay(agent_id: str) -> None:
    """对指定 Agent 的活跃记忆应用重要性衰减。

    直接委托给 MemoryRepository.apply_decay()。
    """
    MemoryRepository.apply_decay(agent_id=agent_id)
