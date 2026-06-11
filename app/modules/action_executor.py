"""
action_executor.py — 行动执行模块
依次执行 plan 中的 actions，并将结果记录到 actions 表。
"""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.modules import perception
from app.storage.repositories import ActionRepository

logger = logging.getLogger(__name__)

WORKSPACE = Path("/root/tools/owagent")
DATA_NOTES_DIR = WORKSPACE / "data" / "notes"
DATA_REPORTS_DIR = WORKSPACE / "data" / "reports"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _sanitize_filename(name: str) -> str:
    """将字符串转为安全的文件名片段。"""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def _write_file(directory: Path, filename: str, content: str) -> Dict[str, Any]:
    """安全地写入文件到指定目录，并返回结果字典。"""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / filename
        resolved_target = target.resolve()
        resolved_dir = directory.resolve()

        # 安全检查：确保目标路径在指定目录之下
        if resolved_dir not in resolved_target.parents and resolved_target != resolved_dir:
            return {"success": False, "error": "path traversal detected"}

        resolved_target.write_text(content, encoding="utf-8")
        return {"success": True, "path": str(resolved_target)}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class ActionExecutor:
    """执行行动序列，并持久化执行结果。"""

    def __init__(self):
        self._last_reply: Optional[str] = None

    def execute(
        self,
        plan: List[Dict[str, Any]],
        agent_id: str,
        goal_id: Any = None,
    ) -> List[Dict[str, Any]]:
        """
        依次执行 plan 中的 actions。

        Args:
            plan: 行动列表，每项为 dict，含 action 和 params。
            agent_id: Agent 标识。
            goal_id: 关联的目标 ID（可选）。

        Returns:
            每项 action 的执行结果列表。
        """
        results: List[Dict[str, Any]] = []

        for step in plan:
            action_type = step.get("action")
            params = step.get("params", {})
            result = self._run_tool(action_type, params)
            results.append(result)

            # 记录到 actions 表
            try:
                ActionRepository.create(
                    agent_id=agent_id,
                    action_type=action_type or "unknown",
                    goal_id=goal_id,
                    input_data=params,
                    result=result,
                    success=result.get("success"),
                    cost=result.get("cost"),
                )
            except Exception as exc:
                logger.warning(f"Failed to record action to DB: {exc}")

        return results

    def run(
        self,
        agent_id: str,
        plan: List[Dict[str, Any]],
        goal_id: Any = None,
    ) -> List[Dict[str, Any]]:
        """
        兼容 agent_loop.py 的调用签名 action_executor.run(agent_id, plan=...)。
        等价于 execute(plan, agent_id, goal_id)。
        """
        return self.execute(plan, agent_id, goal_id=goal_id)

    def _run_tool(
        self,
        action_type: Optional[str],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """执行具体 tool，返回结构化结果字典。"""
        if action_type == "read_rss":
            try:
                data = perception.collect_rss()
                return {"success": True, "data": data}
            except Exception as exc:
                return {"success": False, "error": str(exc)}

        if action_type == "search_web":
            query = params.get("query", "")
            try:
                data = perception.search_web(query)
                return {"success": True, "data": data}
            except Exception as exc:
                return {"success": False, "error": str(exc)}

        if action_type == "write_note":
            title = params.get("title", "note")
            content = params.get("content", "")
            filename = f"{_sanitize_filename(title)}_{_now()}.md"
            return _write_file(DATA_NOTES_DIR, filename, content)

        if action_type == "write_report":
            title = params.get("title", "report")
            content = params.get("content", "")
            filename = f"{_sanitize_filename(title)}_{_now()}.md"
            return _write_file(DATA_REPORTS_DIR, filename, content)

        if action_type == "reply_to_user":
            message = params.get("message", "")
            self._last_reply = message
            return {"success": True, "reply": message}

        return {"success": False, "error": "not implemented"}


# 默认实例，供模块级直接调用
action_executor = ActionExecutor()
