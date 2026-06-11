"""OpenWorld Agent REST API routes."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Query

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    GoalSchema,
    GoalsListResponse,
    LogEntrySchema,
    LogsListResponse,
    MemoriesListResponse,
    MemorySchema,
    StatusResponse,
)
from app.core.scheduler import Scheduler
from app.modules.memory import write_memory
from app.storage.db import get_session
from app.storage.models import Action, Goal, Memory, Reflection
from app.storage.repositories import GoalRepository, MemoryRepository, SelfModelRepository

router = APIRouter(prefix="/api/v1")

AGENT_ID = os.getenv("OWAGENT_ID", "default")
LOGS_DIR = os.getenv("OWAGENT_LOGS_DIR", "/root/tools/owagent/data/logs")


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

@router.get("/status", response_model=StatusResponse)
async def get_status() -> StatusResponse:
    """返回 Agent 当前状态（目标、人格、记忆统计）。"""
    session = get_session()

    # Self model
    self_model = SelfModelRepository.get_or_create(AGENT_ID)

    # Goals stats
    total_goals = session.query(Goal).filter(Goal.agent_id == AGENT_ID).count()
    active_goals = (
        session.query(Goal)
        .filter(Goal.agent_id == AGENT_ID, Goal.status == "active")
        .order_by(Goal.priority.desc())
        .all()
    )

    # Memory stats by type
    mem_types = ["working", "episodic", "semantic", "procedural", "self", "social"]
    memory_stats: dict[str, int] = {}
    for mt in mem_types:
        memory_stats[mt] = (
            session.query(Memory)
            .filter(Memory.agent_id == AGENT_ID, Memory.memory_type == mt)
            .count()
        )
    memory_stats["total"] = (
        session.query(Memory).filter(Memory.agent_id == AGENT_ID).count()
    )

    return StatusResponse(
        agent_id=AGENT_ID,
        identity=self_model.identity or "OpenWorldAgent",
        traits=self_model.traits or {},
        active_goals_count=len(active_goals),
        total_goals_count=total_goals,
        memory_stats=memory_stats,
        current_goals=[g.goal for g in active_goals[:5]],
        open_questions=self_model.open_questions or [],
        updated_at=self_model.updated_at,
    )


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """用户发送消息给 Agent。

    消息被写入 episodic memory，Agent 在下一个 tick 处理。
    """
    memory_id = write_memory(
        agent_id=AGENT_ID,
        memory_type="episodic",
        content=req.message,
        source="user_chat",
        importance=0.8,
        confidence=1.0,
    )

    return ChatResponse(
        agent_id=AGENT_ID,
        memory_id=memory_id,
        status="accepted",
        detail="消息已写入 episodic memory，将在下一个 tick 被 Agent 处理。",
    )


# ---------------------------------------------------------------------------
# Goals
# ---------------------------------------------------------------------------

@router.get("/goals", response_model=GoalsListResponse)
async def list_goals(
    status: str | None = Query(None, description="按状态过滤: active, paused, completed, abandoned, merged"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> GoalsListResponse:
    """查看所有目标。"""
    session = get_session()
    query = session.query(Goal).filter(Goal.agent_id == AGENT_ID)
    if status:
        query = query.filter(Goal.status == status)
    goals = query.order_by(Goal.priority.desc()).limit(limit).offset(offset).all()

    return GoalsListResponse(
        agent_id=AGENT_ID,
        count=len(goals),
        goals=[
            GoalSchema(
                id=str(g.id),
                agent_id=g.agent_id,
                goal=g.goal,
                status=g.status,
                priority=g.priority,
                risk=g.risk,
                origin_memory_ids=g.origin_memory_ids or [],
                related_drives=g.related_drives or [],
                created_at=g.created_at,
                updated_at=g.updated_at,
                parent_goal_id=str(g.parent_goal_id) if g.parent_goal_id else None,
                metadata=g.metadata or {},
            )
            for g in goals
        ],
    )


# ---------------------------------------------------------------------------
# Memories
# ---------------------------------------------------------------------------

@router.get("/memories", response_model=MemoriesListResponse)
async def list_memories(
    memory_type: str | None = Query(None, description="记忆类型: working, episodic, semantic, procedural, self, social"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> MemoriesListResponse:
    """查看记忆。"""
    session = get_session()
    query = session.query(Memory).filter(Memory.agent_id == AGENT_ID)
    if memory_type:
        query = query.filter(Memory.memory_type == memory_type)
    memories = (
        query.order_by(Memory.timestamp.desc())
        .limit(limit)
        .offset(offset)
        .all()
    )

    return MemoriesListResponse(
        agent_id=AGENT_ID,
        memory_type=memory_type,
        count=len(memories),
        memories=[
            MemorySchema(
                memory_id=str(m.id),
                agent_id=m.agent_id,
                memory_type=m.memory_type,
                content=m.content,
                summary=m.summary,
                source=m.source,
                timestamp=m.timestamp,
                importance=m.importance or 0.0,
                confidence=m.confidence or 0.0,
                is_active=m.is_active if m.is_active is not None else True,
            )
            for m in memories
        ],
    )


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------

def _read_jsonl_logs(log_file: str, max_lines: int = 200) -> list[LogEntrySchema]:
    """读取 JSONL 日志文件。"""
    entries: list[LogEntrySchema] = []
    if not os.path.exists(log_file):
        return entries
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                entries.append(
                    LogEntrySchema(
                        timestamp=obj.get("timestamp"),
                        level=obj.get("level", "INFO"),
                        source=obj.get("source", "agent"),
                        message=obj.get("message", ""),
                        metadata=obj.get("metadata", {}),
                    )
                )
            except json.JSONDecodeError:
                entries.append(
                    LogEntrySchema(
                        timestamp=None,
                        level="RAW",
                        source="file",
                        message=line,
                        metadata={},
                    )
                )
            if len(entries) >= max_lines:
                break
    return entries


@router.get("/logs", response_model=LogsListResponse)
async def list_logs(
    limit: int = Query(100, ge=1, le=500),
    source: str | None = Query(None, description="日志来源过滤: agent, action, reflection, file"),
) -> LogsListResponse:
    """查看日志。

    优先读取 data/logs/ 下的 JSONL 文件；若不存在，则从 actions 和 reflections 表汇总。
    """
    logs: list[LogEntrySchema] = []

    # 1. 尝试读取 JSONL 日志文件
    log_file = os.path.join(LOGS_DIR, f"{AGENT_ID}.jsonl")
    file_logs = _read_jsonl_logs(log_file, max_lines=limit)
    logs.extend(file_logs)

    # 2. 若 JSONL 为空，回退到数据库 actions / reflections
    if not logs:
        session = get_session()

        actions = (
            session.query(Action)
            .filter(Action.agent_id == AGENT_ID)
            .order_by(Action.created_at.desc())
            .limit(limit // 2)
            .all()
        )
        for a in actions:
            logs.append(
                LogEntrySchema(
                    timestamp=a.created_at.isoformat() if a.created_at else None,
                    level="INFO",
                    source="action",
                    message=f"Action {a.action_type}: {json.dumps(a.input, ensure_ascii=False)}",
                    metadata={
                        "action_id": str(a.id),
                        "goal_id": str(a.goal_id) if a.goal_id else None,
                        "success": a.success,
                        "result": a.result,
                    },
                )
            )

        reflections = (
            session.query(Reflection)
            .filter(Reflection.agent_id == AGENT_ID)
            .order_by(Reflection.created_at.desc())
            .limit(limit // 2)
            .all()
        )
        for r in reflections:
            logs.append(
                LogEntrySchema(
                    timestamp=r.created_at.isoformat() if r.created_at else None,
                    level="INFO",
                    source="reflection",
                    message=r.content or "",
                    metadata={
                        "reflection_id": str(r.id),
                        "period": r.period,
                        "self_updates": r.self_updates,
                        "goal_updates": r.goal_updates,
                        "memory_updates": r.memory_updates,
                    },
                )
            )

        # 按时间倒序排列
        logs.sort(
            key=lambda x: x.timestamp or "",
            reverse=True,
        )
        logs = logs[:limit]

    # 过滤 source
    if source:
        logs = [log for log in logs if log.source == source]

    return LogsListResponse(
        agent_id=AGENT_ID,
        count=len(logs),
        logs=logs,
    )
