from datetime import datetime

from sqlalchemy import DateTime, Float, Integer
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fasting_glucose_mg_dl: Mapped[float] = mapped_column(Float)
    insulin_resistance_index: Mapped[float] = mapped_column(Float)
    bmi: Mapped[float] = mapped_column(Float)
    systolic_bp: Mapped[float] = mapped_column(Float)
    hba1c_percent: Mapped[float] = mapped_column(Float)
    two_hour_glucose_mg_dl: Mapped[float] = mapped_column(Float)
    age: Mapped[int] = mapped_column(Integer)
    waist_circumference_cm: Mapped[float] = mapped_column(Float)
    fasting_insulin_uIU_ml: Mapped[float] = mapped_column(Float)
    random_glucose_mg_dl: Mapped[float] = mapped_column(Float)
    probability: Mapped[float] = mapped_column(Float)
    prediction: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
