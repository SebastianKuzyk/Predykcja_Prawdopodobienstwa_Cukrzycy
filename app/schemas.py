from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PatientInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "fasting_glucose_mg_dl": 60,
                    "insulin_resistance_index": 0.15,
                    "bmi": 22.0,
                    "systolic_bp": 110,
                    "hba1c_percent": 4.8,
                    "two_hour_glucose_mg_dl": 120,
                    "age": 30,
                    "waist_circumference_cm": 75,
                    "fasting_insulin_uIU_ml": 6,
                    "random_glucose_mg_dl": 100,
                }
            ]
        }
    )

    fasting_glucose_mg_dl: float = Field(gt=0, le=500, description="Glukoza na czczo (mg/dL)")
    insulin_resistance_index: float = Field(gt=0, le=40, description="Wskaźnik insulinooporności")
    bmi: float = Field(gt=0, le=80, description="BMI (kg/m²)")
    systolic_bp: float = Field(gt=0, le=250, description="Ciśnienie skurczowe (mm Hg)")
    hba1c_percent: float = Field(gt=0, le=20, description="HbA1c (%)")
    two_hour_glucose_mg_dl: float = Field(gt=0, le=500, description="Glukoza po 2 godzinach (mg/dL)")
    age: int = Field(gt=0, le=120, description="Wiek w latach")
    waist_circumference_cm: float = Field(gt=0, le=200, description="Obwód talii (cm)")
    fasting_insulin_uIU_ml: float = Field(gt=0, le=300, description="Insulina na czczo (μU/ml)")
    random_glucose_mg_dl: float = Field(gt=0, le=500, description="Glukoza przygodna (mg/dL)")

    def to_features(self) -> dict[str, float]:
        return {
            "fasting_glucose_mg_dl": self.fasting_glucose_mg_dl,
            "insulin_resistance_index": self.insulin_resistance_index,
            "bmi": self.bmi,
            "systolic_bp": self.systolic_bp,
            "hba1c_percent": self.hba1c_percent,
            "two_hour_glucose_mg_dl": self.two_hour_glucose_mg_dl,
            "age": self.age,
            "waist_circumference_cm": self.waist_circumference_cm,
            "fasting_insulin_uIU_ml": self.fasting_insulin_uIU_ml,
            "random_glucose_mg_dl": self.random_glucose_mg_dl,
        }


class PredictionRead(BaseModel):
    id: int
    fasting_glucose_mg_dl: float
    insulin_resistance_index: float
    bmi: float
    systolic_bp: float
    hba1c_percent: float
    two_hour_glucose_mg_dl: float
    age: int
    waist_circumference_cm: float
    fasting_insulin_uIU_ml: float
    random_glucose_mg_dl: float
    probability: float
    probability_percent: float
    prediction: int
    risk_level: str
    risk_label: str
    risk_color: str
    risk_badge: str
    risk_bar: str
    classification_label: str
    created_at: datetime
