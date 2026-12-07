from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import DATABASE_URL, DATA_DIR


class Base(DeclarativeBase):
    pass


connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    from app import db_models  # noqa: F401

    if DATABASE_URL.startswith("sqlite"):
        tables = inspect(engine).get_table_names()
        if "predictions" in tables:
            columns = {column["name"] for column in inspect(engine).get_columns("predictions")}
            if "fasting_glucose_mg_dl" not in columns:
                with engine.begin() as connection:
                    connection.execute(text("ALTER TABLE predictions RENAME TO predictions_poprzednie"))
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
