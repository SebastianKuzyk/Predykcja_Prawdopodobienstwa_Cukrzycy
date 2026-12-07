"""Wczytywanie nowych przypadków z CSV i zapis wyników do CSV."""

import io

import pandas as pd

from app.forms import FORM_FIELDS, FormError, parse_form
from app.ml import FEATURES
from app.schemas import PatientInput, PredictionRead

COLUMN_ALIASES = {
    "fasting_glucose_mg_dl": "fasting_glucose_mg_dl",
    "glukoza_na_czczo": "fasting_glucose_mg_dl",
    "insulin_resistance_index": "insulin_resistance_index",
    "wskaznik_insulinoopornosci": "insulin_resistance_index",
    "bmi": "bmi",
    "systolic_bp": "systolic_bp",
    "cisnienie_skurczowe": "systolic_bp",
    "hba1c_percent": "hba1c_percent",
    "hba1c": "hba1c_percent",
    "two_hour_glucose_mg_dl": "two_hour_glucose_mg_dl",
    "glukoza_po_2_godzinach": "two_hour_glucose_mg_dl",
    "age": "age",
    "wiek": "age",
    "waist_circumference_cm": "waist_circumference_cm",
    "obwod_talii": "waist_circumference_cm",
    "fasting_insulin_uiU_ml": "fasting_insulin_uIU_ml",
    "fasting_insulin_uiu_ml": "fasting_insulin_uIU_ml",
    "insulina_na_czczo": "fasting_insulin_uIU_ml",
    "random_glucose_mg_dl": "random_glucose_mg_dl",
    "glukoza_przygodna": "random_glucose_mg_dl",
}

REQUIRED_COLUMNS = [field["name"] for field in FORM_FIELDS]


def _normalize_header(name: object) -> str:
    folded = str(name).strip().lower().translate(str.maketrans("ąćęłńóśźż", "acelnoszz"))
    key = folded.replace(" ", "_")
    return COLUMN_ALIASES.get(key, key)


def parse_patients_csv(text: str) -> tuple[list[PatientInput], list[str]]:
    try:
        frame = pd.read_csv(io.StringIO(text))
    except pd.errors.ParserError:
        return [], ["Nie udało się odczytać pliku CSV."]
    frame = frame.rename(columns={column: _normalize_header(column) for column in frame.columns})
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        return [], [f"Brak kolumn w pliku CSV: {', '.join(missing)}."]
    if len(frame) > 300:
        return [], ["Plik CSV może mieć najwyżej 300 wierszy."]

    patients: list[PatientInput] = []
    messages: list[str] = []
    for position, record in enumerate(frame.to_dict(orient="records"), start=2):
        raw = {}
        for column in REQUIRED_COLUMNS:
            cell = record.get(column, "")
            raw[column] = "" if pd.isna(cell) else str(cell)
        try:
            patients.append(parse_form(raw))
        except FormError as exc:
            messages.append(f"Wiersz {position}: {exc.message}")
    return patients, messages


def predictions_to_csv(rows: list[PredictionRead], high_risk_only: bool = False) -> str:
    selected = [row for row in rows if row.probability >= 0.5] if high_risk_only else rows
    columns = ["data", *FEATURES, "probability", "prediction", "risk_level"]
    records = []
    for row in selected:
        record = {"data": row.created_at.strftime("%Y-%m-%d %H:%M")}
        for name in FEATURES:
            record[name] = getattr(row, name)
        record["probability"] = row.probability
        record["prediction"] = row.prediction
        record["risk_level"] = row.risk_level
        records.append(record)
    return pd.DataFrame(records, columns=columns).to_csv(index=False)
