"""Agent Loop - 主循环: 感知→目标→行动→反思"""
from __future__ import annotations
import logging, json, os, time
from app.modules.perception import collect_all
from app.modules.memory import write_memory, retrieve_memory as _retrieve
from app.storage.repositories import GoalRepository, ActionRepository, MemoryRepository, ReflectionRepository
from app.modules.goal_generator import GoalGenerator
from app.llm import deepseek_chat

logger = logging.getLogger(__name__)
_goal_gen = None
def _get_goal_gen():
    global _goal_gen
    if _goal_gen is None: _goal_gen = GoalGenerator()
    return _goal_gen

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
        from app.storage.models import Memory as MemModel
        from app.storage.db import get_session
        sess = get_session()
        user_msgs = sess.query(MemModel).filter(MemModel.agent_id==agent_id,MemModel.source=="user_chat").order_by(MemModel.timestamp.desc()).limit(3).all()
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
    
    # 5. 执行最紧急目标
    try:
        active = GoalRepository.get_active_by_agent(agent_id)
        if active:
            urgent = active[0]
            gt = urgent.goal.lower()
            taken = []
            if any(k in gt for k in ["论文","阅读","paper"]):
                try:
                    from app.modules.perception import search_web
                    r = search_web(urgent.goal[:80]); result_text = str(r)[:200] if r else "no results"
                except Exception as se: result_text = f"search failed: {se}"
                ActionRepository.create(agent_id,"search_web",goal_id=urgent.id,input_data={"query":urgent.goal[:80]},result={"status":"done","output":result_text},success=True); taken.append("search_web")
            if any(k in gt for k in ["新闻","调查","了解"]):
                try:
                    from app.modules.perception import collect_rss
                    r = collect_rss(); result_text = str([x.get("content","")[:30] for x in r[:3]])
                except Exception as se: result_text = f"rss failed: {se}"
                ActionRepository.create(agent_id,"read_rss",goal_id=urgent.id,input_data={"source":"news"},result={"status":"done","output":result_text},success=True); taken.append("read_rss")
            if any(k in gt for k in ["记忆","压缩","管理系统"]):
                try:
                    np = f"data/notes/{urgent.id}.md"; os.makedirs("data/notes",exist_ok=True)
                    with open(np,"w") as nf: nf.write(f"# {urgent.goal}\n\n")
                    result_text = f"saved to {np}"
                except Exception as se: result_text = f"write failed: {se}"
                ActionRepository.create(agent_id,"write_note",goal_id=urgent.id,input_data={"topic":urgent.goal[:60]},result={"status":"done","output":result_text},success=True); taken.append("write_note")
            if not taken:
                ActionRepository.create(agent_id,"search_web",goal_id=urgent.id,input_data={"query":urgent.goal[:80]},result={"status":"planned"},success=True)
            logger.info(f"actions: {taken}")
    except Exception as e: logger.warning(f"execution failed: {e}")
    
    # 6. 反思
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
            logger.info(f"reflection saved: {rr.id}")
    except Exception as e: logger.warning(f"reflection failed: {e}")
    
    logger.info(f"tick end: {agent_id}")

def daily(agent_id):
    tick(agent_id)
    try: MemoryRepository.apply_decay(agent_id)
    except: pass
    # self model update from reflections
    try:
        refs = ReflectionRepository.get_recent(agent_id, 10)
        adj = {}
        for ref in refs:
            for u in (ref.self_updates or []):
                if isinstance(u,dict) and u.get("is_stable") and u.get("evidence_count",0)>=2:
                    tb = u.get("trait_or_belief","")
                    if tb:
                        for t in ["curiosity","caution","sociality","consistency","resource_sensitivity"]:
                            if t in tb.lower(): adj[t] = adj.get(t,0)+0.05; break
        if adj:
            from app.storage.repositories import SelfModelRepository
            sm = SelfModelRepository.get_or_create(agent_id)
            traits = dict(sm.traits or {})
            for k,v in adj.items(): traits[k] = min(1.0,max(0.0,traits.get(k,0.5)+v))
            SelfModelRepository.update(agent_id,{"traits":traits})
            logger.info(f"traits updated: {adj}")
    except Exception as e: logger.warning(f"self model update failed: {e}")
    logger.info(f"daily done: {agent_id}")

def weekly(agent_id):
    for _ in range(7): daily(agent_id)
    logger.info(f"weekly done: {agent_id}")
