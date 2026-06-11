"""SQLAlchemy ORM models."""
import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Text, Float, Boolean, ForeignKey, JSON
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy import types as sa_types
from app.storage.db import Base

class Memory(Base):
    __tablename__ = "memories"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_id = Column(String, nullable=False, default="default")
    memory_type = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    summary = Column(Text); source = Column(String)
    timestamp = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    importance = Column(Float, default=0.5); confidence = Column(Float, default=0.5)
    decay_rate = Column(Float, default=0.01); embedding = Column(JSON, nullable=True)
    extra_metadata = Column(JSONB, default=dict); is_active = Column(Boolean, default=True)

class MemoryEdge(Base):
    __tablename__ = "memory_edges"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_id = Column(String, nullable=False, default="default")
    source_memory_id = Column(UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False)
    target_memory_id = Column(UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False)
    relation_type = Column(String, nullable=False); strength = Column(Float, default=0.5)
    evidence = Column(Text)
    created_at = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    source = relationship("Memory", foreign_keys=[source_memory_id])
    target = relationship("Memory", foreign_keys=[target_memory_id])

class SelfModel(Base):
    __tablename__ = "self_model"
    agent_id = Column(String, primary_key=True, default="default")
    identity = Column(String, default="OpenWorldAgent")
    traits = Column(JSONB, default=lambda: {"curiosity":0.5,"caution":0.5,"sociality":0.3,"resource_sensitivity":0.5,"consistency":0.5})
    stable_beliefs = Column(JSONB, default=list); current_goals = Column(JSONB, default=list)
    known_weaknesses = Column(JSONB, default=list); open_questions = Column(JSONB, default=list)
    updated_at = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

class Goal(Base):
    __tablename__ = "goals"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_id = Column(String, nullable=False, default="default"); goal = Column(Text, nullable=False)
    status = Column(String, nullable=False, default="active")
    origin_memory_ids = Column(JSONB, default=list); related_drives = Column(JSONB, default=list)
    priority = Column(Float, default=0.5); risk = Column(Text)
    created_at = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    parent_goal_id = Column(UUID(as_uuid=True), ForeignKey("goals.id"), nullable=True)
    extra_metadata = Column(JSONB, default=dict)

class Action(Base):
    __tablename__ = "actions"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_id = Column(String, nullable=False, default="default")
    goal_id = Column(UUID(as_uuid=True), ForeignKey("goals.id"), nullable=True)
    action_type = Column(String, nullable=False); input = Column(JSONB, default=dict)
    result = Column(JSONB, default=dict); success = Column(Boolean)
    cost = Column(JSONB, default=dict)
    created_at = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

class Reflection(Base):
    __tablename__ = "reflections"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_id = Column(String, nullable=False, default="default"); period = Column(String, nullable=False)
    content = Column(Text, nullable=False); self_updates = Column(JSONB, default=list)
    goal_updates = Column(JSONB, default=list); memory_updates = Column(JSONB, default=list)
    created_at = Column(sa_types.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
