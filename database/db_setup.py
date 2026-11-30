from datetime import datetime, timezone
import os

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///bi_platform.db")
engine = create_engine(DATABASE_URL)
Base = declarative_base()
Session = sessionmaker(bind=engine)


def _now():
    return datetime.now(timezone.utc)


class UploadedFile(Base):
    __tablename__ = "uploaded_files"
    id = Column(Integer, primary_key=True)
    filename = Column(String)
    rows = Column(Integer)
    columns = Column(Integer)
    timestamp = Column(DateTime, default=_now)


class QueryLog(Base):
    __tablename__ = "query_history"
    id = Column(Integer, primary_key=True)
    question = Column(Text)
    sql_query = Column(Text)
    success = Column(Integer)
    timestamp = Column(DateTime, default=_now)


def init_db():
    Base.metadata.create_all(engine)


def log_upload(filename: str, rows: int, cols: int):
    try:
        with Session() as s:
            s.add(UploadedFile(filename=filename, rows=rows, columns=cols))
            s.commit()
    except Exception:
        pass  # logging must never break the app


def log_query(question: str, sql: str | None, success: bool):
    try:
        with Session() as s:
            s.add(QueryLog(question=question, sql_query=sql, success=int(success)))
            s.commit()
    except Exception:
        pass


def recent_queries(limit: int = 8) -> list[QueryLog]:
    try:
        with Session() as s:
            return (s.query(QueryLog).filter(QueryLog.success == 1)
                    .order_by(QueryLog.id.desc()).limit(limit).all())
    except Exception:
        return []


if __name__ == "__main__":
    init_db()
    print("Database ready.")
