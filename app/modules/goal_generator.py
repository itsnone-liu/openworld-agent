"""goal_generator.py — 目标生成模块

基于当前观察、记忆、世界模型和自我模型，调用 LLM 生成候选目标，
经 GoalGate 三层审核后存入数据库并返回 approved goals。
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import openai
import yaml

from app.core.prompts import GOAL_GENERATOR_PROMPT
from app.modules.gates import GoalGate
from app.storage.repositories import GoalRepository

logger = logging.getLogger(__name__)

# DeepSeek API 配置
DEEPSEEK_API_KEY = "sk-25ef0a58ce174aa8b1e5607a433bf2c2"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

# 元驱动力配置缓存
_drives_cache: Optional[Dict[str, Any]] = None


def _get_drives_config() -> Dict[str, Any]:
    """读取 config/drives.yaml 中的元驱动力配置（带缓存）。"""
    global _drives_cache
    if _drives_cache is not None:
        return _drives_cache
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "config", "drives.yaml"
    )
    config_path = os.path.abspath(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    _drives_cache = data.get("drives", {})
    return _drives_cache


def _get_client() -> openai.OpenAI:
    """获取 DeepSeek OpenAI 客户端实例。"""
    return openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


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


def _call_llm_json(
    prompt: str, temperature: float = 0.7, max_tokens: int = 2048
) -> Optional[Dict[str, Any]]:
    """调用 DeepSeek Chat API 并尝试将返回内容解析为 JSON。"""
    client = _get_client()
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Output ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        raw = resp.choices[0].message.content or ""
        raw = _clean_json_block(raw)
        return json.loads(raw)
    except Exception as exc:
        logger.warning(f"LLM JSON parse failed in GoalGenerator: {exc}")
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


class GoalGenerator:
    """目标生成器。

    基于观察、记忆、世界模型和自我模型，调用 LLM 生成候选目标，
    经 GoalGate 三层审核（规则门、证据门、LLM 语义门）后，将通过的目标
    持久化到数据库，并返回 approved goals 列表。
    """

    def __init__(self, goal_gate: Optional[GoalGate] = None):
        self.drives = _get_drives_config()
        self.gate = goal_gate or GoalGate()

    def evaluate(
        self,
        agent_id: str,
        observations: List[Dict[str, Any]],
        memories: List[Dict[str, Any]],
        world_model: Optional[Dict[str, Any]] = None,
        self_model: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """生成候选目标并通过 GoalGate 过滤。

        调用 LLM 基于当前输入生成候选目标，要求每个目标必须包含
        ``origin_memory_ids``、``related_drives`` 和 ``risk``。
        通过 GoalGate 三层审核的目标会被写入数据库（GoalRepository），
        并附带 ``goal_id`` 与 ``status`` 字段返回。

        Args:
            agent_id: Agent 标识符。
            observations: 当前 tick 的观察列表，每项通常含 ``source``、``content``。
            memories: 检索到的相关记忆列表，每项通常含 ``id``、``content``、
                      ``importance``、``confidence`` 等。
            world_model: 世界模型摘要（建议直接传入 ``WorldModel.get_summary()`` 结果）。
            self_model: 自我模型摘要（建议为序列化后的 dict）。

        Returns:
            审核通过的 goal dict 列表，按 LLM 给出的顺序排列。
            每个 dict 额外包含 ``goal_id``（数据库 UUID）和 ``status``。
        """
        world_model = world_model or {}
        self_model = self_model or {}

        prompt = _render_prompt(
            GOAL_GENERATOR_PROMPT,
            {
                "observations": observations,
                "memories": memories,
                "world_model": world_model,
                "self_model": self_model,
                "drives": self.drives,
            },
        )

        result = _call_llm_json(prompt, temperature=0.7, max_tokens=2048)
        if result is None:
            logger.warning(
                "GoalGenerator.evaluate: LLM returned None, no goals generated"
            )
            return []

        raw_goals = result.get("goals", [])
        if not raw_goals:
            logger.info("GoalGenerator.evaluate: LLM returned empty goals list")
            return []

        approved_goals: List[Dict[str, Any]] = []
        context = {
            "drives": self.drives,
            "constraints": list(self.gate.forbidden_words),
            "self_model": self_model,
            "world_model": world_model,
        }

        for idx, goal in enumerate(raw_goals):
            if not isinstance(goal, dict):
                logger.debug(
                    f"GoalGenerator.evaluate: skipping non-dict goal at index {idx}"
                )
                continue

            # 前置字段校验（与 GoalGate.rule_gate 对齐，提前失败减少开销）
            origin_ids = goal.get("origin_memory_ids") or []
            drives = goal.get("related_drives") or []
            risk = goal.get("risk")

            if len(origin_ids) < 2:
                logger.debug(
                    f"GoalGenerator.evaluate: goal {idx} has insufficient origin_memory_ids"
                )
                continue
            if len(drives) < 1:
                logger.debug(
                    f"GoalGenerator.evaluate: goal {idx} has no related_drives"
                )
                continue
            if not risk or not str(risk).strip():
                logger.debug(f"GoalGenerator.evaluate: goal {idx} has empty risk")
                continue

            # 若 LLM 未返回 scores，补充默认分数使 evidence_gate 可正常计算
            if "scores" not in goal:
                priority = float(goal.get("priority", 0.5))
                goal["scores"] = {
                    "evidence_strength": 0.6,
                    "drive_alignment": 0.6,
                    "novelty": 0.5,
                    "feasibility": min(1.0, max(0.3, priority * 1.2)),
                    "abstraction_penalty": 0.0,
                }

            # GoalGate 三层审核
            if not self.gate.check(goal, context=context):
                logger.debug(
                    f"GoalGenerator.evaluate: goal {idx} failed GoalGate"
                )
                continue

            # 写入数据库
            try:
                db_goal = GoalRepository.create(
                    agent_id=agent_id,
                    goal_text=goal.get("goal", ""),
                    origin_memory_ids=list(origin_ids),
                    related_drives=list(drives),
                    priority=float(goal.get("priority", 0.5)),
                    risk=str(risk),
                )
                goal["goal_id"] = str(db_goal.id)
                goal["status"] = db_goal.status
                approved_goals.append(goal)
                logger.info(
                    f"GoalGenerator.evaluate: approved and saved goal {db_goal.id}"
                )
            except Exception as exc:
                logger.warning(
                    f"GoalGenerator.evaluate: failed to save goal to DB: {exc}"
                )
                continue

        return approved_goals

    def select_most_urgent(
        self, goals: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[Dict[str, Any]]:
        """选择优先级最高的 active goal。

        Args:
            goals: 候选目标列表。若提供，直接在该列表中筛选 ``status == "active"``
                   并返回 ``priority`` 最大者；若未提供或列表为空，返回 ``None``。

        Returns:
            优先级最高的 active goal dict，若无候选则返回 ``None``。
        """
        if not goals:
            return None

        active_goals = [g for g in goals if g.get("status") == "active"]
        if not active_goals:
            return None

        return max(active_goals, key=lambda g: float(g.get("priority", 0.0)))
