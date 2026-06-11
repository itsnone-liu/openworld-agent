"""self_model.py — 自我模型模块

维护 Agent 对自身的认知模型，包括人格特征（traits）、稳定信念、当前目标、
已知弱点和开放问题。
数据持久化在 self_model 表，通过 SelfModelRepository 操作。
"""

import logging
from typing import Any, Dict, List, Optional

from app.storage.models import SelfModel as SelfModelORM
from app.storage.repositories import SelfModelRepository
from app.modules.gates import SelfModelGate

logger = logging.getLogger(__name__)

_DEFAULT_TRAITS = {
    "curiosity": 0.5,
    "caution": 0.5,
    "sociality": 0.3,
    "resource_sensitivity": 0.5,
    "consistency": 0.5,
}


class SelfModel:
    """Agent 的自我模型。

    负责加载、查询和更新 Agent 对自身的认知。
    所有写入操作均通过 SelfModelRepository 与 self_model 表交互。
    """

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self._sm: SelfModelORM = SelfModelRepository.get_or_create(agent_id)
        self._gate = SelfModelGate()
        self._traits: Dict[str, float] = {}
        self._load()

    def _load(self):
        """从数据库加载自我模型数据并缓存 traits。"""
        raw_traits = self._sm.traits or {}
        if not isinstance(raw_traits, dict):
            raw_traits = {}
        self._traits = {k: float(raw_traits.get(k, v)) for k, v in _DEFAULT_TRAITS.items()}

    def get_traits(self) -> Dict[str, float]:
        """返回人格特征字典。

        包含五个维度：
        - curiosity: 好奇心
        - caution: 谨慎程度
        - sociality: 社交倾向
        - resource_sensitivity: 资源敏感度
        - consistency: 一致性 / 稳定性

        Returns:
            Dict[str, float] 各特征值域通常为 [0.0, 1.0]。
        """
        return dict(self._traits)

    def propose_update(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """提出自我模型更新，交由 SelfModelGate 审核，不直接写入数据库。

        Args:
            updates: 更新提案，可包含两类键：
                1) 数据库字段（traits, stable_beliefs, current_goals 等）
                2) Gate 审核元数据（evidence_count, time_span_days）
                   若缺失，Gate 将按默认值判断，通常会导致审核失败。

        Returns:
            Dict，格式如下：
            {
                "approved": bool,
                "reason": str,
                "pending_updates": Dict[str, Any]  # 仅 approved=True 时存在，可直接传给 apply_update
            }
        """
        # 构造 Gate 审核所需的 payload：保留所有字段，确保 evidence_count / time_span_days 存在
        gate_payload = {
            "evidence_count": updates.get("evidence_count", 0),
            "time_span_days": updates.get("time_span_days", 0.0),
            **{k: v for k, v in updates.items() if k not in ("evidence_count", "time_span_days", "evidence")},
        }

        context = {
            "current_self_model": self.get_summary(),
            "evidence": updates.get("evidence", []),
        }

        approved = self._gate.check(gate_payload, context=context)

        if approved:
            pending = {k: v for k, v in updates.items()
                       if k not in ("evidence_count", "time_span_days", "evidence")}
            logger.info(f"SelfModel update proposed and approved for agent={self.agent_id}")
            return {
                "approved": True,
                "reason": "SelfModelGate check passed",
                "pending_updates": pending,
            }
        else:
            logger.info(f"SelfModel update proposed but rejected for agent={self.agent_id}")
            return {
                "approved": False,
                "reason": "SelfModelGate check failed",
            }

    def apply_update(self, updates: Dict[str, Any]) -> None:
        """通过 SelfModelRepository 将更新直接写入数据库。

        注意：调用方应确保 updates 已经过 propose_update / SelfModelGate 审核，
        或来自可信的内部流程。

        Args:
            updates: 要写入 self_model 表的字典，例如 {"traits": {...}}。
        """
        SelfModelRepository.update(self.agent_id, updates)
        # 刷新本地缓存
        self._sm = SelfModelRepository.get_or_create(self.agent_id)
        self._load()
        logger.info(f"SelfModel update applied for agent={self.agent_id}")

    def get_summary(self) -> Dict[str, Any]:
        """返回自我模型摘要。

        Returns:
            Dict 包含：
            - agent_id: Agent 标识
            - identity: 身份标识
            - traits: 人格特征字典
            - stable_beliefs: 稳定信念列表
            - current_goals: 当前目标列表
            - known_weaknesses: 已知弱点列表
            - open_questions: 开放问题列表
            - updated_at: 最后更新时间
        """
        return {
            "agent_id": self.agent_id,
            "identity": self._sm.identity,
            "traits": self.get_traits(),
            "stable_beliefs": list(self._sm.stable_beliefs or []),
            "current_goals": list(self._sm.current_goals or []),
            "known_weaknesses": list(self._sm.known_weaknesses or []),
            "open_questions": list(self._sm.open_questions or []),
            "updated_at": self._sm.updated_at.isoformat() if self._sm.updated_at else None,
        }
