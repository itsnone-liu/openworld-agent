"""Memory graph operations: edge management, subgraph traversal, and pattern detection."""

import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from app.storage.db import get_session
from app.storage.models import Memory, MemoryEdge
from app.storage.repositories import MemoryEdgeRepository


def add_edge(
    source_id: str,
    target_id: str,
    relation_type: str,
    strength: float = 0.5,
    evidence: Optional[str] = None,
    agent_id: str = "default",
) -> str:
    """Create a directed edge between two memories.

    Args:
        source_id: UUID string of the source memory.
        target_id: UUID string of the target memory.
        relation_type: Relationship type (e.g. 'caused_by', 'similar_to').
        strength: Edge weight (0~1).
        evidence: Optional textual evidence.
        agent_id: Agent identifier.

    Returns:
        The UUID string of the newly created edge.
    """
    edge = MemoryEdgeRepository.create(
        source_id=uuid.UUID(source_id),
        target_id=uuid.UUID(target_id),
        relation_type=relation_type,
        strength=strength,
        evidence=evidence,
        agent_id=agent_id,
    )
    return str(edge.id)


def query_subgraph(
    memory_id: str,
    depth: int = 2,
    agent_id: str = "default",
) -> Dict[str, Any]:
    """BFS traversal of memory graph (both in/out edges) around a given node.

    Args:
        memory_id: UUID string of the central memory.
        depth: BFS depth limit.
        agent_id: Agent identifier.

    Returns:
        Dict with:
            - nodes: list of memory id strings
            - edges: list of dicts with keys source, target, type, strength
    """
    root_id = uuid.UUID(memory_id)
    visited = {root_id}
    current_level = {root_id}
    edges: List[Dict[str, Any]] = []
    session = get_session()

    for _ in range(depth):
        if not current_level:
            break
        next_level = set()
        for mid in current_level:
            # Outgoing edges
            for e in (
                session.query(MemoryEdge)
                .filter(
                    MemoryEdge.source_memory_id == mid,
                    MemoryEdge.agent_id == agent_id,
                )
                .all()
            ):
                edges.append(
                    {
                        "source": str(e.source_memory_id),
                        "target": str(e.target_memory_id),
                        "type": e.relation_type,
                        "strength": e.strength,
                    }
                )
                tid = e.target_memory_id
                if tid not in visited:
                    next_level.add(tid)
                    visited.add(tid)

            # Incoming edges
            for e in (
                session.query(MemoryEdge)
                .filter(
                    MemoryEdge.target_memory_id == mid,
                    MemoryEdge.agent_id == agent_id,
                )
                .all()
            ):
                edges.append(
                    {
                        "source": str(e.source_memory_id),
                        "target": str(e.target_memory_id),
                        "type": e.relation_type,
                        "strength": e.strength,
                    }
                )
                sid = e.source_memory_id
                if sid not in visited:
                    next_level.add(sid)
                    visited.add(sid)

        current_level = next_level

    return {
        "nodes": [str(n) for n in visited],
        "edges": edges,
    }


def detect_pattern(
    agent_id: str,
    min_count: int = 3,
    min_days: int = 7,
) -> List[Dict[str, Any]]:
    """Detect recurring patterns in an agent's memories.

    Memories are clustered by a composite key derived from *memory_type* and
    metadata fields (category, event_type, pattern).  A cluster qualifies as a
    pattern when it contains at least ``min_count`` memories spanning at
    least ``min_days``.

    Args:
        agent_id: Agent identifier.
        min_count: Minimum number of memories to qualify.
        min_days: Minimum span in days between earliest and latest memory.

    Returns:
        List of pattern dicts, each containing:
            - memories: list of memory records
            - pattern_type: str
            - count: int
            - span_days: int
    """
    session = get_session()
    memories = (
        session.query(Memory)
        .filter(Memory.agent_id == agent_id, Memory.is_active.is_(True))
        .all()
    )

    clusters: Dict[str, List[Memory]] = {}
    for mem in memories:
        category = ""
        if mem.metadata and isinstance(mem.metadata, dict):
            category = str(
                mem.metadata.get("category")
                or mem.metadata.get("event_type")
                or mem.metadata.get("pattern")
                or ""
            )
        key = f"{mem.memory_type}::{category}" if category else mem.memory_type
        clusters.setdefault(key, []).append(mem)

    patterns: List[Dict[str, Any]] = []
    for key, mems in clusters.items():
        if len(mems) < min_count:
            continue
        sorted_mems = sorted(
            mems,
            key=lambda m: m.timestamp or datetime.min.replace(tzinfo=timezone.utc),
        )
        earliest = sorted_mems[0].timestamp
        latest = sorted_mems[-1].timestamp
        if earliest is None or latest is None:
            continue
        span_seconds = (latest - earliest).total_seconds()
        span_days = int(span_seconds / 86400)
        if span_days >= min_days:
            patterns.append(
                {
                    "memories": [
                        {
                            "id": str(m.id),
                            "agent_id": m.agent_id,
                            "memory_type": m.memory_type,
                            "content": m.content,
                            "timestamp": m.timestamp.isoformat() if m.timestamp else None,
                            "metadata": m.metadata,
                        }
                        for m in sorted_mems
                    ],
                    "pattern_type": key,
                    "count": len(sorted_mems),
                    "span_days": span_days,
                }
            )

    patterns.sort(key=lambda p: p["span_days"], reverse=True)
    return patterns
