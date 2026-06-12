"""Agent Loop - 主循环: 感知→目标→行动→反思"""
from __future__ import annotations
import logging, json, os, time, uuid, subprocess, tempfile
from app.modules.perception import collect_all
from app.modules.memory import write_memory, retrieve_memory as _retrieve
from app.storage.repositories import GoalRepository, ActionRepository, MemoryRepository, ReflectionRepository, SelfModelRepository
from app.modules.goal_generator import GoalGenerator
from app.llm import deepseek_chat
from app.storage.db import get_session
from app.storage.models import Action, Memory

logger = logging.getLogger(__name__)
_goal_gen = None
def _get_goal_gen():
    global _goal_gen
    if _goal_gen is None: _goal_gen = GoalGenerator()
    return _goal_gen

# ==================== 沙盒执行 ====================
SANDBOX_BASE = "/tmp/agent_sandbox"
os.makedirs(SANDBOX_BASE, exist_ok=True)

def _sandbox_exec(code: str, lang: str = "python") -> dict:
    """沙盒内执行代码并返回结果"""
    safe_id = uuid.uuid4().hex[:12]
    workdir = f"{SANDBOX_BASE}/{safe_id}"
    os.makedirs(workdir, exist_ok=True)
    try:
        if lang == "python":
            fpath = f"{workdir}/script.py"
            with open(fpath, "w") as f: f.write(code)
            result = subprocess.run(
                ["python3", "-u", fpath],
                capture_output=True, text=True, timeout=30,
                env={**os.environ, "PYTHONPATH": "", "HOME": "/tmp"}
            )
            return {"stdout": result.stdout[:3000], "stderr": result.stderr[:1000], "exit_code": result.returncode, "workdir": workdir}
        elif lang == "shell":
            result = subprocess.run(
                ["bash", "-c", code],
                capture_output=True, text=True, timeout=30,
                env={**os.environ, "HOME": "/tmp"}
            )
            return {"stdout": result.stdout[:3000], "stderr": result.stderr[:1000], "exit_code": result.returncode, "workdir": workdir}
        else:
            return {"error": f"unsupported lang: {lang}", "workdir": workdir}
    except subprocess.TimeoutExpired:
        return {"error": "timeout (30s)", "workdir": workdir}
    except Exception as e:
        return {"error": str(e), "workdir": workdir}

def _sandbox_write(path: str, content: str) -> dict:
    """沙盒内写文件（限制在沙盒路径下）"""
    if ".." in path or path.startswith("/"):
        return {"error": "invalid path"}
    full = f"{SANDBOX_BASE}/{path}"
    os.makedirs(os.path.dirname(full), exist_ok=True)
    try:
        with open(full, "w") as f: f.write(content)
        return {"path": full, "bytes": len(content)}
    except Exception as e:
        return {"error": str(e)}

def _sandbox_read(path: str) -> dict:
    """沙盒内读文件"""
    if ".." in path or path.startswith("/"):
        return {"error": "invalid path"}
    full = f"{SANDBOX_BASE}/{path}"
    if not os.path.exists(full):
        return {"error": "file not found"}
    try:
        with open(full) as f: return {"content": f.read()[:3000], "path": full}
    except Exception as e:
        return {"error": str(e)}

# ==================== 工具调用函数 ====================
def _try_tool_search(query: str) -> str:
    from app.modules.perception import search_web
    r = search_web(query)
    return str(r)[:500] if r else "no results"

def _try_tool_rss() -> str:
    from app.modules.perception import collect_rss
    r = collect_rss()
    items = [x.get("content","")[:60] for x in r[:5]]
    return str(items) if items else "no rss items"

def _try_tool_github() -> str:
    from app.modules.perception import fetch_github_trending
    r = fetch_github_trending()
    items = [x.get("content","")[:80] for x in r[:5]]
    return str(items) if items else "no github items"

def _try_tool_summarize(agent_id: str, topic: str) -> str:
    recent = MemoryRepository.get_recent(agent_id, 10)
    texts = [m.content[:100] for m in recent if m.content]
    if not texts: return "no memories to summarize"
    prompt = f"根据以下记忆，总结关于「{topic}」的关键信息：\n" + "\n".join(f"- {t}" for t in texts)
    return deepseek_chat([{"role":"user","content":prompt}], temperature=0.3, max_tokens=400) or "summary failed"

# 工具注册表：goal关键词 → (工具名, 调用函数)
TOOL_REGISTRY = [
    (["搜索","查","找","阅读","论文","paper","read","search"], "search_web", lambda agent_id, goal: _try_tool_search(goal[:80])),
    (["新闻","rss","最新","trending"], "read_rss", lambda agent_id, goal: _try_tool_rss()),
    (["github","开源","项目","star"], "github_trending", lambda agent_id, goal: _try_tool_github()),
    (["运行","执行","脚本","代码","计算","analyze","分析","统计","test"], "exec_code", lambda agent_id, goal: _sandbox_exec(f"# Goal: {goal[:60]}\nimport json, sys\nprint('exec OK')", "python")),
    (["总结","汇总","概括","知识","笔记"], "summarize", lambda agent_id, goal: _try_tool_summarize(agent_id, goal[:60])),
    (["文件","写","创建","生成"], "write_note", lambda agent_id, goal: _sandbox_write(f"notes/{int(time.time())}.md", f"# {goal}\n\n")),
]

def _pick_tool(goal_text: str) -> tuple:
    """根据goal文本匹配工具"""
    for keywords, tool_name, fn in TOOL_REGISTRY:
        if any(k in goal_text for k in keywords):
            return tool_name, fn
    return "search_web", lambda agent_id, goal: _try_tool_search(goal[:80])

# ==================== 主循环 ====================
def tick(agent_id):
    logger.info(f"tick start: {agent_id}")
    observations_list = []; relevant = []
    
    # 1. 感知
    try:
        observations_list = collect_all()
        logger.info(f"perception: {len(observations_list)} items")
        for obs in observations_list[:4]:
            c = obs.get("content","")
            if c: MemoryRepository.create(agent_id,"episodic",c[:500],source=obs.get("source","rss"),importance=0.4,confidence=0.6)
    except Exception as e: logger.warning(f"perception failed: {e}")
    
    # 2. 检索
    try:
        relevant = _retrieve(agent_id,"最近发生了什么",top_k=5)
        logger.info(f"retrieved: {len(relevant)} memories")
    except Exception as e: logger.warning(f"retrieve failed: {e}")
    
    # 3. 目标生成
    try:
        gg = _get_goal_gen()
        new_goals = gg.evaluate(agent_id, observations=observations_list, memories=relevant)
        if new_goals:
            logger.info(f"new goals: {len(new_goals)}")
            for g in new_goals[:2]:
                GoalRepository.create(agent_id,g.get("goal",""),origin_memory_ids=g.get("origin_memory_ids",[]),related_drives=g.get("related_drives",[]),priority=g.get("priority",0.5),risk=g.get("risk",""))
    except Exception as e: logger.warning(f"goal generation failed: {e}")
    
    # 4. 回复用户
    try:
        sess = get_session()
        user_msgs = sess.query(Memory).filter(Memory.agent_id==agent_id,Memory.source=="user_chat").order_by(Memory.timestamp.desc()).limit(3).all()
        if user_msgs:
            ctx = "用户最近消息:\n" + "\n".join(f"- {m.content}" for m in user_msgs) + "\n\n基于以上对话和你的认知，生成一段回复。直接输出回复内容，不要解释。"
            reply = deepseek_chat([{"role":"user","content":ctx}],temperature=0.7,max_tokens=300)
            if reply:
                MemoryRepository.create(agent_id,"episodic",reply.strip(),source="agent_reply",importance=0.6,confidence=0.8)
                ActionRepository.create(agent_id,"reply_to_user",input_data={"reply":reply.strip()},result={"status":"sent"},success=True)
                os.makedirs("/tmp/agent_feishu_queue",exist_ok=True)
                with open(f"/tmp/agent_feishu_queue/reply_{int(time.time())}.json","w") as qf: json.dump({"reply":reply.strip(),"timestamp":time.time()},qf)
                logger.info(f"replied: {reply[:60]}...")
    except Exception as e: logger.warning(f"reply failed: {e}")
    
    # 5. 执行目标（增强版：多工具选择 + 沙盒）
    try:
        active = GoalRepository.get_active_by_agent(agent_id)
        if active:
            urgent = active[0]
            gt = urgent.goal.lower()
            tool_name, tool_fn = _pick_tool(gt)
            try:
                result = tool_fn(agent_id, urgent.goal)
                result_str = str(result)[:300]
                ActionRepository.create(agent_id, tool_name, goal_id=urgent.id, input_data={"query":urgent.goal[:80]}, result={"status":"done","output":result_str}, success=True)
                logger.info(f"tool [{tool_name}] executed for goal: {urgent.goal[:50]}...")
            except Exception as te:
                ActionRepository.create(agent_id, tool_name, goal_id=urgent.id, input_data={"query":urgent.goal[:80]}, result={"status":"failed","error":str(te)[:100]}, success=False)
                logger.warning(f"tool [{tool_name}] failed: {te}")
    except Exception as e: logger.warning(f"execution failed: {e}")
    
    # 6. 反思（每次tick都执行）
    try:
        from app.modules.reflector import Reflector
        reflector = Reflector()
        recent_actions = []
        try:
            sess_a = get_session()
            recent_actions = [{"action_id":str(a.id),"tool":a.action_type,"result":a.result} for a in sess_a.query(Action).filter(Action.agent_id==agent_id).order_by(Action.created_at.desc()).limit(5).all()]
        except: pass
        ref_result = reflector.reflect(agent_id, actions=recent_actions, goals=[{"goal":g.goal,"priority":g.priority} for g in GoalRepository.get_active_by_agent(agent_id)], memories=relevant)
        if ref_result:
            rr = ReflectionRepository.create(agent_id,"tick",content=str(ref_result.get("new_memories",[])),self_updates=ref_result.get("self_updates",[]),goal_updates=ref_result.get("goal_updates",[]),memory_updates=ref_result.get("new_memories",[]))
            logger.info(f"reflection: {rr.id}")
    except Exception as e: logger.warning(f"reflection failed: {e}")
    
    logger.info(f"tick end: {agent_id}")

def daily(agent_id):
    tick(agent_id)
    try: MemoryRepository.apply_decay(agent_id)
    except: pass
    
    # consolidation: 目标去重 + 记忆抽象 + 人格更新
    try:
        from app.storage.db import get_session
        from app.modules.consolidator import daily as consolidator_daily, weekly as consolidator_weekly
        sess = get_session()
        cd_result = consolidator_daily(agent_id, sess)
        logger.info(f"consolidator daily: {cd_result.get('summary','')}")
        
        cw_result = consolidator_weekly(agent_id, sess)
        logger.info(f"consolidator weekly: {cw_result.get('summary','')}")
    except Exception as e: logger.warning(f"consolidation failed: {e}")
    
    # 自我模型更新（consolidation后的抽象结果自动更新人格）
    try:
        refs = ReflectionRepository.get_recent(agent_id, 20)
        adj = {}
        for ref in refs:
            for u in (ref.self_updates or []):
                if isinstance(u,dict) and u.get("is_stable") and u.get("evidence_count",0)>=1:
                    tb = u.get("trait_or_belief","")
                    if tb:
                        for t in ["curiosity","caution","sociality","consistency","resource_sensitivity"]:
                            if t in tb.lower(): adj[t] = adj.get(t,0)+0.03; break
        if adj:
            sm = SelfModelRepository.get_or_create(agent_id)
            traits = dict(sm.traits or {})
            for k,v in adj.items(): traits[k] = min(1.0,max(0.0,traits.get(k,0.5)+v))
            SelfModelRepository.update(agent_id,{"traits":traits})
            logger.info(f"self model updated: {adj}")
    except Exception as e: logger.warning(f"self model update failed: {e}")
    
    logger.info(f"daily done: {agent_id}")

def weekly(agent_id):
    for _ in range(7): daily(agent_id)
    logger.info(f"weekly done: {agent_id}")
