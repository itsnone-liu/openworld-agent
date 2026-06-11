"""Repository layer."""
import uuid
from datetime import datetime, timezone
from typing import Optional, List
from sqlalchemy import text
from app.storage.db import get_session
from app.storage.models import Memory, MemoryEdge, SelfModel, Goal, Action, Reflection

class MemoryRepository:
    @staticmethod
    def create(agent_id, memory_type, content, summary=None, source=None, importance=0.5, confidence=0.5, decay_rate=0.01, embedding=None, metadata=None):
        s = get_session()
        m = Memory(agent_id=agent_id, memory_type=memory_type, content=content, summary=summary, source=source, importance=importance, confidence=confidence, decay_rate=decay_rate, embedding=embedding, extra_metadata=metadata or {})
        s.add(m); s.commit(); return m
    @staticmethod
    def get_by_id(mid):
        return get_session().query(Memory).filter(Memory.id == mid).first()
    @staticmethod
    def get_by_agent_type(agent_id, memory_type, limit=50, offset=0):
        return get_session().query(Memory).filter(Memory.agent_id == agent_id, Memory.memory_type == memory_type, Memory.is_active == True).order_by(Memory.timestamp.desc()).limit(limit).offset(offset).all()
    @staticmethod
    def apply_decay(agent_id="default"):
        s = get_session()
        s.execute(text("UPDATE memories SET importance = importance * (1 - decay_rate) WHERE agent_id = :aid AND memory_type IN ('episodic','working') AND is_active = TRUE AND importance > 0.1"), {"aid": agent_id}); s.commit()
        s.query(Memory).filter(Memory.agent_id == agent_id, Memory.is_active == True, Memory.importance < 0.1).update({"is_active": False}); s.commit()
    @staticmethod
    def search_by_embedding(agent_id, embedding, top_k=20):
        return get_session().query(Memory).filter(Memory.agent_id == agent_id, Memory.is_active == True).order_by(Memory.importance.desc()).limit(top_k).all()

class MemoryEdgeRepository:
    @staticmethod
    def create(source_id, target_id, relation_type, strength=0.5, evidence=None, agent_id="default"):
        s = get_session()
        e = MemoryEdge(agent_id=agent_id, source_memory_id=source_id, target_memory_id=target_id, relation_type=relation_type, strength=strength, evidence=evidence)
        s.add(e); s.commit(); return e
    @staticmethod
    def get_subgraph(memory_id, depth=2, agent_id="default"):
        edges, visited, current = [], {memory_id}, {memory_id}
        s = get_session()
        for _ in range(depth):
            if not current: break
            nxt = set()
            for mid in current:
                for e in s.query(MemoryEdge).filter(MemoryEdge.source_memory_id == mid, MemoryEdge.agent_id == agent_id).all():
                    edges.append({"id":str(e.id),"source":str(e.source_memory_id),"target":str(e.target_memory_id),"type":e.relation_type,"strength":e.strength})
                    if e.target_memory_id not in visited: nxt.add(e.target_memory_id); visited.add(e.target_memory_id)
                for e in s.query(MemoryEdge).filter(MemoryEdge.target_memory_id == mid, MemoryEdge.agent_id == agent_id).all():
                    edges.append({"id":str(e.id),"source":str(e.source_memory_id),"target":str(e.target_memory_id),"type":e.relation_type,"strength":e.strength})
                    if e.source_memory_id not in visited: nxt.add(e.source_memory_id); visited.add(e.source_memory_id)
            current = nxt
        return {"nodes":[str(n) for n in visited],"edges":edges}

class SelfModelRepository:
    @staticmethod
    def get_or_create(agent_id="default"):
        s = get_session(); sm = s.query(SelfModel).filter(SelfModel.agent_id == agent_id).first()
        if not sm: sm = SelfModel(agent_id=agent_id); s.add(sm); s.commit()
        return sm
    @staticmethod
    def update(agent_id, updates):
        s = get_session(); updates["updated_at"] = datetime.now(timezone.utc)
        s.query(SelfModel).filter(SelfModel.agent_id == agent_id).update(updates); s.commit()

class GoalRepository:
    @staticmethod
    def create(agent_id, goal_text, origin_memory_ids=None, related_drives=None, priority=0.5, risk=None):
        s = get_session()
        g = Goal(agent_id=agent_id, goal=goal_text, origin_memory_ids=origin_memory_ids or [], related_drives=related_drives or [], priority=priority, risk=risk)
        s.add(g); s.commit(); return g
    @staticmethod
    def get_by_id(gid): return get_session().query(Goal).filter(Goal.id == gid).first()
    @staticmethod
    def get_active_by_agent(agent_id="default"):
        return get_session().query(Goal).filter(Goal.agent_id == agent_id, Goal.status == "active").order_by(Goal.priority.desc()).all()
    @staticmethod
    def update_status(gid, status):
        s = get_session(); s.query(Goal).filter(Goal.id == gid).update({"status": status, "updated_at": datetime.now(timezone.utc)}); s.commit()

class ActionRepository:
    @staticmethod
    def create(agent_id, action_type, goal_id=None, input_data=None, result=None, success=None, cost=None):
        s = get_session()
        a = Action(agent_id=agent_id, action_type=action_type, goal_id=goal_id, input=input_data or {}, result=result or {}, success=success, cost=cost or {})
        s.add(a); s.commit(); return a
    @staticmethod
    def get_by_goal(goal_id):
        return get_session().query(Action).filter(Action.goal_id == goal_id).order_by(Action.created_at).all()

class ReflectionRepository:
    @staticmethod
    def create(agent_id, period, content, self_updates=None, goal_updates=None, memory_updates=None):
        s = get_session()
        r = Reflection(agent_id=agent_id, period=period, content=content, self_updates=self_updates or [], goal_updates=goal_updates or [], memory_updates=memory_updates or [])
        s.add(r); s.commit(); return r
    @staticmethod
    def get_recent(agent_id="default", limit=10):
        return get_session().query(Reflection).filter(Reflection.agent_id == agent_id).order_by(Reflection.created_at.desc()).limit(limit).all()
