"""Pydantic schemas for OpenWorld Agent API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

class StatusResponse(BaseModel):
    agent_id: str
    identity: str
    traits: dict[str, float]
    active_goals_count: int
    total_goals_count: int
    memory_stats: dict[str, int]
    current_goals: list[str]
    open_questions: list[str]
    updated_at: Optional[datetime] = None


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户发送给 Agent 的消息")


class ChatResponse(BaseModel):
    agent_id: str
    memory_id: Optional[str] = None
    status: str = Field(..., description="消息接收状态")
    detail: str = Field(..., description="处理说明")


# ---------------------------------------------------------------------------
# Goals
# ---------------------------------------------------------------------------

class GoalSchema(BaseModel):
    id: str
    agent_id: str
    goal: str
    status: str
    priority: float
    risk: Optional[str] = None
    origin_memory_ids: list[str] = Field(default_factory=list)
    related_drives: list[str] = Field(default_factory=list)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    parent_goal_id: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    class Config:
        from_attributes = True


class GoalsListResponse(BaseModel):
    agent_id: str
    count: int
    goals: list[GoalSchema]


# ---------------------------------------------------------------------------
# Memories
# ---------------------------------------------------------------------------

class MemorySchema(BaseModel):
    memory_id: str
    agent_id: str
    memory_type: str
    content: str
    summary: Optional[str] = None
    source: Optional[str] = None
    timestamp: Optional[datetime] = None
    importance: float
    confidence: float
    is_active: bool

    class Config:
        from_attributes = True


class MemoriesListResponse(BaseModel):
    agent_id: str
    memory_type: Optional[str] = None
    count: int
    memories: list[MemorySchema]


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------

class LogEntrySchema(BaseModel):
    timestamp: Optional[str] = None
    level: str = "INFO"
    source: str = "agent"
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class LogsListResponse(BaseModel):
    agent_id: str
    count: int
    logs: list[LogEntrySchema]
