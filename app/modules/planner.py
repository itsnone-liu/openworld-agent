"""
planner.py — 规划模块
将目标（goal）转为行动序列 [{action, params}, ...]。
简单实现：根据 goal 内容匹配预设的 action 模板。
"""

from typing import Any, Dict, List

# 预设 action 模板：根据关键词匹配对应的行动序列
ACTION_TEMPLATES: List[Dict[str, Any]] = [
    {
        "patterns": ["rss", "订阅", "feed", "新闻", "最新"],
        "actions": [{"action": "read_rss", "params": {}}],
    },
    {
        "patterns": ["搜索", "查找", "search", "query", "了解", "什么是", "怎么样", "如何"],
        "actions": [{"action": "search_web", "params": {"query": "{goal}"}}],
    },
    {
        "patterns": ["笔记", "记录", "note", "记下"],
        "actions": [{"action": "write_note", "params": {"title": "note", "content": "{goal}"}}],
    },
    {
        "patterns": ["报告", "周报", "report", "分析", "总结"],
        "actions": [{"action": "write_report", "params": {"title": "report", "content": "{goal}"}}],
    },
    {
        "patterns": ["回复", "回答", "reply", "告诉用户", "通知用户"],
        "actions": [{"action": "reply_to_user", "params": {"message": "{goal}"}}],
    },
]


def _fill_params(actions: List[Dict[str, Any]], goal: str) -> List[Dict[str, Any]]:
    """将模板参数中的 {goal} 占位符替换为实际 goal 文本。"""
    filled: List[Dict[str, Any]] = []
    for act in actions:
        new_act = {"action": act["action"], "params": {}}
        for k, v in act["params"].items():
            if isinstance(v, str) and "{goal}" in v:
                new_act["params"][k] = v.replace("{goal}", goal)
            else:
                new_act["params"][k] = v
        filled.append(new_act)
    return filled


def make_plan(goal: str) -> List[Dict[str, Any]]:
    """
    将 goal 转为行动序列 [{action, params}, ...]。

    简单实现：根据 goal 内容匹配预设的 action 模板。
    若未匹配到任何模板，默认执行 search_web + reply_to_user。
    """
    if not goal or not isinstance(goal, str):
        return []

    goal_lower = goal.lower()

    for template in ACTION_TEMPLATES:
        for pat in template["patterns"]:
            if pat in goal_lower:
                return _fill_params(template["actions"], goal)

    # 默认回退：先搜索，再回复用户
    return [
        {"action": "search_web", "params": {"query": goal}},
        {"action": "reply_to_user", "params": {"message": goal}},
    ]


class Planner:
    """规划器封装类，兼容 agent_loop.py 的调用方式 planner.make_plan(agent_id, goal=...)。"""

    def make_plan(self, agent_id: str, goal: str) -> List[Dict[str, Any]]:
        """agent_id 被保留用于未来扩展，当前仅委托给 make_plan(goal)。"""
        return make_plan(goal)


# 默认实例，供模块级直接调用
planner = Planner()
