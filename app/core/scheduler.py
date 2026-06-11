"""
Scheduler - 基于 APScheduler 的任务调度器

提供三种定时任务：
- tick:   每小时整点执行
- daily:  每天 0:00 执行
- weekly: 每周日 0:00 执行
"""

from __future__ import annotations

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore

from app.core.agent_loop import tick, daily, weekly


class Scheduler:
    """基于 APScheduler BackgroundScheduler 的调度器。"""

    def __init__(self, db_url: str | None = None) -> None:
        """
        初始化调度器。

        Args:
            db_url: 可选的 SQLAlchemy 数据库 URL。若未提供，将尝试复用
                    app.storage.db 中的已有引擎；若仍失败则回退到内存模式。
        """
        jobstores: dict[str, object] = {}

        if db_url:
            jobstores["default"] = SQLAlchemyJobStore(url=db_url)
        else:
            # 尝试复用项目已有的 SQLAlchemy 引擎，否则回退到内存模式
            try:
                from app.storage.db import engine as db_engine
                jobstores["default"] = SQLAlchemyJobStore(engine=db_engine)
            except Exception:
                pass  # 使用 APScheduler 默认内存存储

        self.scheduler = BackgroundScheduler(jobstores=jobstores)
        self._agent_id: str | None = None

    def start(self, agent_id: str) -> None:
        """
        启动调度。

        Args:
            agent_id: 当前智能体 ID，会作为参数传递给 tick / daily / weekly。
        """
        self._agent_id = agent_id

        # 每小时整点执行 tick
        self.scheduler.add_job(
            tick,
            trigger=CronTrigger(minute=0),
            args=(agent_id,),
            id=f"{agent_id}_tick",
            replace_existing=True,
        )

        # 每天 0:00 执行 daily
        self.scheduler.add_job(
            daily,
            trigger=CronTrigger(hour=0, minute=0),
            args=(agent_id,),
            id=f"{agent_id}_daily",
            replace_existing=True,
        )

        # 每周日 0:00 执行 weekly
        self.scheduler.add_job(
            weekly,
            trigger=CronTrigger(day_of_week="sun", hour=0, minute=0),
            args=(agent_id,),
            id=f"{agent_id}_weekly",
            replace_existing=True,
        )

        self.scheduler.start()

    def stop(self) -> None:
        """停止调度器。"""
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
        self._agent_id = None
