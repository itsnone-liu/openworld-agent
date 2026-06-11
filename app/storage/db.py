"""Database connection and initialization."""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
from sqlalchemy.ext.declarative import declarative_base

DATABASE_URL = os.getenv("OWAGENT_DB_URL", "postgresql://postgres@localhost:5432/openworld_agent")
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5)
SessionFactory = sessionmaker(bind=engine)
Session = scoped_session(SessionFactory)
Base = declarative_base()

def init_db():
    with engine.connect() as conn:
        conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
    Base.metadata.create_all(bind=engine)

def get_session():
    return Session()
