"""Feishu bot - 消息推送队列"""
import json, os, time, logging, httpx
logger = logging.getLogger(__name__)

def send_message(text):
    """写队列，由外部 cron 读取后发飞书"""
    try:
        qdir = "/tmp/agent_feishu_queue"
        os.makedirs(qdir, exist_ok=True)
        with open(f"{qdir}/reply_{int(time.time())}.json","w") as f:
            json.dump({"reply":text,"timestamp":time.time()}, f)
        return True
    except Exception as e:
        logger.warning(f"feishu queue write failed: {e}")
        return False
