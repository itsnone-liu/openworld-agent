"""world_model.py — 世界模型模块

维护 Agent 对外部世界的认知模型，包括关注领域、环境假设和开放问题。
数据持久化在 self_model 表的 open_questions 和 metadata（若存在）或 stable_beliefs 字段中。
"""

import json
import logging
from typing import Any, Dict, List

from app.storage.models import SelfModel
from app.storage.repositories import SelfModelRepository

logger = logging.getLogger(__name__)

_WM_BELIEF_TAG = "[world_model]"


def _self_model_has_metadata_column() -> bool:
    """检查 self_model 表是否已存在 metadata 列。"""
    try:
        return "metadata" in {c.name for c in SelfModel.__table__.columns}
    except Exception:
        return False


class WorldModel:
    """Agent 的世界模型。

    负责根据新的观察（observations）和记忆（memories）持续更新对外部世界的认知。
    持久化数据通过 SelfModelRepository 写入 self_model 表：
      - open_questions: 当前尚未解答的开放问题
      - metadata/stable_beliefs: 存放 world_model 的 metadata（关注领域等）
    """

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self._use_metadata_col = _self_model_has_metadata_column()
        self._sm = SelfModelRepository.get_or_create(agent_id)
        self._load()

    def _get_wm_data(self) -> Dict[str, Any]:
        """从 self_model 记录中读取世界模型 metadata。"""
        if self._use_metadata_col:
            raw = getattr(self._sm, "metadata", None) or {}
            if isinstance(raw, dict):
                return raw
            try:
                return json.loads(raw) if isinstance(raw, str) else {}
            except Exception:
                return {}
        else:
            beliefs = list(self._sm.stable_beliefs or [])
            for b in beliefs:
                if isinstance(b, str) and b.startswith(_WM_BELIEF_TAG):
                    try:
                        return json.loads(b[len(_WM_BELIEF_TAG):])
                    except Exception as exc:
                        logger.warning(f"Failed to parse world_model belief: {exc}")
                    break
            return {}

    def _load(self):
        """从 self_model 加载世界模型相关数据。"""
        self.open_questions: List[str] = list(self._sm.open_questions or [])
        wm_data = self._get_wm_data()
        self.focus_areas: List[str] = list(wm_data.get("focus_areas", []))
        self.environment_assumptions: List[str] = list(wm_data.get("environment_assumptions", []))

    def _build_wm_payload(self) -> Dict[str, Any]:
        """构造待持久化的 world_model metadata 结构。"""
        return {
            "focus_areas": self.focus_areas,
            "environment_assumptions": self.environment_assumptions,
        }

    def _persist(self):
        """将当前世界模型状态写回 self_model 表。"""
        payload = self._build_wm_payload()

        if self._use_metadata_col:
            updates = {
                "open_questions": self.open_questions,
                "metadata": payload,
            }
        else:
            wm_belief = _WM_BELIEF_TAG + json.dumps(payload, ensure_ascii=False)
            beliefs = list(self._sm.stable_beliefs or [])
            new_beliefs = [b for b in beliefs if not (isinstance(b, str) and b.startswith(_WM_BELIEF_TAG))]
            new_beliefs.append(wm_belief)
            updates = {
                "open_questions": self.open_questions,
                "stable_beliefs": new_beliefs,
            }

        SelfModelRepository.update(self.agent_id, updates)
        self._sm = SelfModelRepository.get_or_create(self.agent_id)

    def update(self, observations: List[Dict[str, Any]], memories: List[Dict[str, Any]]) -> None:
        """根据新观察和记忆更新世界模型。

        当前实现采用启发式规则：
        - 从 observations 中提取 source 作为候选关注领域；
        - 从高重要性、低置信度的 memory 中生成开放问题；
        - 从包含假设语义的内容中提取环境假设；
        - 去重后持久化。

        Args:
            observations: 观察列表，每个元素为 dict，通常含 source 和 content。
            memories: 记忆列表，每个元素为 dict，通常含 content、importance、confidence。
        """
        # 1. 从 observations 提取信息
        for obs in observations:
            source = obs.get("source")
            content = obs.get("content", "")
            if source and isinstance(source, str):
                area = source.split(":")[0] if ":" in source else source
                if area and area not in self.focus_areas:
                    self.focus_areas.append(area)

            if isinstance(content, str) and "?" in content:
                question = content.strip()
                if question and question not in self.open_questions:
                    self.open_questions.append(question)

        # 2. 从 memories 提取信息
        for mem in memories:
            content = mem.get("content", "")
            importance = float(mem.get("importance", 0.5))
            confidence = float(mem.get("confidence", 0.5))

            if importance > 0.7 and confidence < 0.5:
                if isinstance(content, str) and content not in self.open_questions:
                    self.open_questions.append(content)

            if isinstance(content, str):
                lowered = content.lower()
                if any(k in lowered for k in ("假设", "assume", "presumably", "likely", "probably")):
                    if content not in self.environment_assumptions:
                        self.environment_assumptions.append(content)

        # 3. 限制长度，避免无限增长
        self.open_questions = self.open_questions[-50:]
        self.focus_areas = self.focus_areas[-20:]
        self.environment_assumptions = self.environment_assumptions[-20:]

        self._persist()
        logger.info(
            f"WorldModel updated for agent={self.agent_id}: "
            f"focus_areas={len(self.focus_areas)}, open_questions={len(self.open_questions)}"
        )

    def get_summary(self) -> Dict[str, Any]:
        """返回当前世界模型摘要。

        Returns:
            Dict 包含：
            - agent_id: Agent 标识
            - focus_areas: 关注的领域列表
            - environment_assumptions: 环境假设列表
            - open_questions: 开放问题列表
            - total_questions: 开放问题数量
        """
        return {
            "agent_id": self.agent_id,
            "focus_areas": list(self.focus_areas),
            "environment_assumptions": list(self.environment_assumptions),
            "open_questions": list(self.open_questions),
            "total_questions": len(self.open_questions),
        }
