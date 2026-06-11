"""reflector.py — 反思模块

基于本轮行动、目标、记忆和世界模型，调用 LLM 生成结构化反思结果，
输出候选的记忆更新、自我模型更新和目标更新，**不直接写入数据库**。
所有写入需经 agent_loop 调用 gates 审核后执行。
"""

import json
import logging
from typing import Any, Dict, List, Optional

import openai

from app.core.prompts import REFLECTOR_PROMPT

logger = logging.getLogger(__name__)

# DeepSeek API 配置
DEEPSEEK_API_KEY = "sk-25ef0a58ce174aa8b1e5607a433bf2c2"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

_client: Optional[openai.OpenAI] = None


def _get_client() -> openai.OpenAI:
    """获取 DeepSeek OpenAI 客户端实例（带单例缓存）。"""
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


def _call_llm_json(
    prompt: str, temperature: float = 0.5, max_tokens: int = 2048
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
        logger.warning(f"LLM JSON parse failed in Reflector: {exc}")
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


class Reflector:
    """反思器。

    调用 DeepSeek API 对本轮行动进行多维度反思，返回结构化的候选更新，
    供 agent_loop 经各 Gate 审核后再决定是否写入数据库。
    """

    def reflect(
        self,
        agent_id: str,
        actions: List[Dict[str, Any]],
        goals: List[Dict[str, Any]],
        memories: List[Dict[str, Any]],
        world_model: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """对本轮行动进行反思。

        Args:
            agent_id: Agent 标识符。
            actions: 本轮已执行的行动列表，每项通常含 ``action_id``、``tool``、
                     ``result`` 等。
            goals: 本轮关联的目标列表，通常包含当前激活的目标。
            memories: 检索到的相关记忆列表。
            world_model: 当前世界模型摘要。若未提供，使用空字典。

        Returns:
            结构化字典，包含以下键：
            - ``new_memories``: 建议新增或变更的记忆列表（由 LLM 的
              ``proposed_memory_updates`` 映射而来）。
            - ``self_updates``: 建议的自我模型更新列表（由 LLM 的
              ``self_model_impact`` 映射而来）。
            - ``goal_updates``: 建议的目标状态更新列表（由 LLM 的
              ``proposed_goal_updates`` 映射而来）。
            若 LLM 调用失败或返回空，则各字段为 ``[]``。
        """
        world_model = world_model or {}

        prompt = _render_prompt(
            REFLECTOR_PROMPT,
            {
                "last_goal": goals,
                "plan": actions,
                "action_results": actions,
                "observations": [],
                "memories": memories,
                "world_model": world_model,
                "self_model": {},
            },
        )

        result = _call_llm_json(prompt, temperature=0.5, max_tokens=2048)
        if result is None:
            logger.warning(
                f"Reflector.reflect(agent_id={agent_id}): LLM returned None"
            )
            return {"new_memories": [], "self_updates": [], "goal_updates": []}

        # 将 LLM 输出映射为 agent_loop / gates 期望的结构
        new_memories = result.get("proposed_memory_updates") or []
        self_updates = result.get("self_model_impact") or []
        goal_updates = result.get("proposed_goal_updates") or []

        # 若 LLM 未返回标准字段，尝试兼容其他常见键名
        if not new_memories and "memory_updates" in result:
            new_memories = result["memory_updates"]
        if not self_updates and "self_updates" in result:
            self_updates = result["self_updates"]
        if not goal_updates and "goal_updates" in result:
            goal_updates = result["goal_updates"]

        logger.info(
            f"Reflector.reflect(agent_id={agent_id}): "
            f"new_memories={len(new_memories)}, "
            f"self_updates={len(self_updates)}, "
            f"goal_updates={len(goal_updates)}"
        )

        return {
            "new_memories": new_memories,
            "self_updates": self_updates,
            "goal_updates": goal_updates,
        }
