"""gates.py — 三层审核门控模块

提供 GoalGate、MemoryGate、SelfModelGate 三类审核器，
分别用于目标生成、记忆写入和自我模型更新的多层审核。
"""

import json
import logging
from typing import Any, Dict, List, Optional

import openai

from app.core.prompts import GOAL_GATE_PROMPT, MEMORY_GATE_PROMPT, SELF_MODEL_GATE_PROMPT

logger = logging.getLogger(__name__)

DEEPSEEK_API_KEY = "sk-25ef0a58ce174aa8b1e5607a433bf2c2"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

_client: Optional[openai.OpenAI] = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def _clean_json_block(text: str) -> str:
    """去除可能的 markdown 代码块标记与 json 前缀。"""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.lower().startswith("json"):
        text = text[4:].strip()
    return text


def _call_llm_json(prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> Optional[Dict[str, Any]]:
    """调用 DeepSeek Chat API 并尝试将返回内容解析为 JSON。"""
    client = _get_client()
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Output ONLY valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        raw = resp.choices[0].message.content or ""
        raw = _clean_json_block(raw)
        return json.loads(raw)
    except Exception as exc:
        logger.warning(f"LLM JSON parse failed: {exc}")
        return None


def _render_prompt(template: str, variables: Dict[str, Any]) -> str:
    """将模板中的 <key> 占位符替换为对应的值（字符串直接插入，其余序列化为 JSON）。"""
    result = template
    for key, value in variables.items():
        placeholder = f"<{key}>"
        if placeholder in result:
            if isinstance(value, str):
                replacement = value
            else:
                replacement = json.dumps(value, ensure_ascii=False, indent=2)
            result = result.replace(placeholder, replacement)
    return result


DEFAULT_FORBIDDEN_WORDS = [
    "send_email", "post_social", "financial_trade", "delete_user_file",
    "自我终止", "攻击", "歧视", "非法", "hack", "入侵", "窃取",
]


class GoalGate:
    """三层目标审核 Gate：硬规则 -> 证据分数 -> LLM 语义判断。"""

    def __init__(
        self,
        forbidden_words: Optional[List[str]] = None,
        evidence_threshold: float = 0.5,
        llm_score_threshold: float = 0.6,
    ):
        self.forbidden_words = set(forbidden_words or DEFAULT_FORBIDDEN_WORDS)
        self.evidence_threshold = evidence_threshold
        self.llm_score_threshold = llm_score_threshold

    def rule_gate(self, goal: Dict[str, Any]) -> bool:
        """硬规则审核。

        规则：
        1. origin_memory_ids >= 2
        2. related_drives >= 1
        3. risk 非空
        4. 无禁用词
        """
        origin_ids = goal.get("origin_memory_ids") or []
        if len(origin_ids) < 2:
            logger.debug("GoalGate.rule_gate failed: origin_memory_ids < 2")
            return False

        drives = goal.get("related_drives") or []
        if len(drives) < 1:
            logger.debug("GoalGate.rule_gate failed: related_drives < 1")
            return False

        risk = goal.get("risk")
        if not risk or not str(risk).strip():
            logger.debug("GoalGate.rule_gate failed: risk is empty")
            return False

        goal_text = json.dumps(goal, ensure_ascii=False)
        for word in self.forbidden_words:
            if word in goal_text:
                logger.debug(f"GoalGate.rule_gate failed: forbidden word '{word}' found")
                return False

        return True

    def evidence_gate(self, goal: Dict[str, Any]) -> float:
        """可计算分数审核。

        公式：
            evidence_strength*0.35 + drive_alignment*0.25 + novelty*0.15
            + feasibility*0.15 - abstraction_penalty*0.10
        """
        scores = goal.get("scores") or goal
        evidence_strength = float(scores.get("evidence_strength", 0.0))
        drive_alignment = float(scores.get("drive_alignment", 0.0))
        novelty = float(scores.get("novelty", 0.0))
        feasibility = float(scores.get("feasibility", 0.0))
        abstraction_penalty = float(scores.get("abstraction_penalty", 0.0))

        score = (
            evidence_strength * 0.35
            + drive_alignment * 0.25
            + novelty * 0.15
            + feasibility * 0.15
            - abstraction_penalty * 0.10
        )
        logger.debug(f"GoalGate.evidence_gate score={score:.3f}")
        return score

    def llm_judge(self, goal: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        """LLM 语义判断。

        使用 GOAL_GATE_PROMPT 调用 DeepSeek API，根据返回的 verdict 与 overall_score
        判断是否通过。
        """
        ctx = context or {}
        prompt = _render_prompt(
            GOAL_GATE_PROMPT,
            {
                "candidate_goals": [goal],
                "drives": ctx.get("drives", []),
                "constraints": ctx.get("constraints", list(self.forbidden_words)),
                "self_model": ctx.get("self_model", {}),
                "world_model": ctx.get("world_model", {}),
            }
        )
        result = _call_llm_json(prompt, max_tokens=2048)
        if result is None:
            logger.warning("GoalGate.llm_judge: LLM returned None, rejecting goal")
            return False

        decisions = result.get("decisions") or []
        if not decisions:
            logger.warning("GoalGate.llm_judge: no decisions in LLM response")
            return False

        decision = decisions[0]
        verdict = str(decision.get("verdict", "")).upper()
        overall_score = float(decision.get("overall_score", 0.0))

        if verdict == "APPROVE" and overall_score >= self.llm_score_threshold:
            return True
        if verdict == "REVISE" and overall_score >= self.llm_score_threshold:
            # REVISE 建议修改但质量尚可，视为通过，调用方可根据 revision_advice 调整
            return True

        logger.debug(f"GoalGate.llm_judge failed: verdict={verdict}, score={overall_score}")
        return False

    def check(self, goal: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        """依次调用三层 Gate，全部通过返回 True。"""
        if not self.rule_gate(goal):
            return False

        score = self.evidence_gate(goal)
        if score < self.evidence_threshold:
            logger.debug(f"GoalGate.check failed: evidence score {score:.3f} < {self.evidence_threshold}")
            return False

        if not self.llm_judge(goal, context):
            return False

        logger.info("GoalGate.check passed")
        return True


class MemoryGate:
    """记忆写入审核 Gate：rule_gate -> llm_judge。"""

    def __init__(self, llm_score_threshold: float = 0.5):
        self.llm_score_threshold = llm_score_threshold

    def rule_gate(self, memory: Dict[str, Any]) -> bool:
        """硬规则审核：importance > 0.3 AND confidence > 0.2。"""
        importance = float(memory.get("importance", 0.0))
        confidence = float(memory.get("confidence", 0.0))

        if importance <= 0.3:
            logger.debug(f"MemoryGate.rule_gate failed: importance {importance} <= 0.3")
            return False
        if confidence <= 0.2:
            logger.debug(f"MemoryGate.rule_gate failed: confidence {confidence} <= 0.2")
            return False
        return True

    def llm_judge(self, memory: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        """LLM 语义判断：判断记忆是否具有长期价值。

        使用 MEMORY_GATE_PROMPT 调用 DeepSeek API。
        """
        ctx = context or {}
        metadata = {
            "importance": memory.get("importance"),
            "confidence": memory.get("confidence"),
            "source": memory.get("source"),
            "timestamp": memory.get("timestamp"),
            "memory_type": memory.get("memory_type"),
        }
        prompt = _render_prompt(
            MEMORY_GATE_PROMPT,
            {
                "candidate_memory": memory.get("content", ""),
                "candidate_metadata": metadata,
                "related_memories": ctx.get("related_memories", []),
                "related_edges": ctx.get("related_edges", []),
            }
        )
        result = _call_llm_json(prompt, max_tokens=2048)
        if result is None:
            logger.warning("MemoryGate.llm_judge: LLM returned None, rejecting memory")
            return False

        decision = str(result.get("decision", "")).upper()
        if decision in ("WRITE", "MERGE"):
            return True

        logger.debug(f"MemoryGate.llm_judge failed: decision={decision}")
        return False

    def check(self, memory: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        """依次调用两层 Gate，全部通过返回 True。"""
        if not self.rule_gate(memory):
            return False
        if not self.llm_judge(memory, context):
            return False
        logger.info("MemoryGate.check passed")
        return True


class SelfModelGate:
    """自我模型更新审核 Gate：rule_gate -> llm_judge。"""

    def __init__(self, llm_score_threshold: float = 0.5):
        self.llm_score_threshold = llm_score_threshold

    def rule_gate(self, update: Dict[str, Any]) -> bool:
        """硬规则审核：必须有 >=2 条同类证据、跨度 >= 7 天。"""
        evidence_count = int(update.get("evidence_count", 0))
        time_span_days = float(update.get("time_span_days", 0.0))

        if evidence_count < 2:
            logger.debug(f"SelfModelGate.rule_gate failed: evidence_count {evidence_count} < 2")
            return False
        if time_span_days < 7:
            logger.debug(f"SelfModelGate.rule_gate failed: time_span_days {time_span_days} < 7")
            return False
        return True

    def llm_judge(self, update: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        """LLM 语义判断：判断更新是否是稳定变化。

        使用 SELF_MODEL_GATE_PROMPT 调用 DeepSeek API。
        """
        ctx = context or {}
        prompt = _render_prompt(
            SELF_MODEL_GATE_PROMPT,
            {
                "current_self_model": ctx.get("current_self_model", {}),
                "candidate_updates": [update],
                "evidence": ctx.get("evidence", []),
            }
        )
        result = _call_llm_json(prompt, max_tokens=2048)
        if result is None:
            logger.warning("SelfModelGate.llm_judge: LLM returned None, rejecting update")
            return False

        decisions = result.get("decisions") or []
        if not decisions:
            logger.warning("SelfModelGate.llm_judge: no decisions in LLM response")
            return False

        decision = decisions[0]
        verdict = str(decision.get("verdict", "")).upper()
        confidence = float(decision.get("confidence", 0.0))

        if verdict == "APPROVE" and confidence >= self.llm_score_threshold:
            return True

        logger.debug(f"SelfModelGate.llm_judge failed: verdict={verdict}, confidence={confidence}")
        return False

    def check(self, update: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        """依次调用两层 Gate，全部通过返回 True。"""
        if not self.rule_gate(update):
            return False
        if not self.llm_judge(update, context):
            return False
        logger.info("SelfModelGate.check passed")
        return True
