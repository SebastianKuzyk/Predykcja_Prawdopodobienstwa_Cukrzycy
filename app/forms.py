from pydantic import ValidationError

from app.schemas import PatientInput

FORM_FIELDS = [
    {
        "name": "fasting_glucose_mg_dl",
        "label": "Glukoza na czczo",
        "unit": "mg/dL",
        "hint": "Stężenie glukozy na czczo.",
        "min": 0,
        "max": 500,
        "step": "any",
        "integer": False,
    },
    {
        "name": "insulin_resistance_index",
        "label": "Wskaźnik insulinooporności",
        "unit": "",
        "hint": "Wskaźnik oporności na insulinę.",
        "min": 0,
        "max": 40,
        "step": "any",
        "integer": False,
    },
    {
        "name": "bmi",
        "label": "BMI",
        "unit": "kg/m²",
        "hint": "Wskaźnik masy ciała.",
        "min": 0,
        "max": 80,
        "step": "any",
        "integer": False,
    },
    {
        "name": "systolic_bp",
        "label": "Ciśnienie skurczowe",
        "unit": "mm Hg",
        "hint": "Skurczowe ciśnienie krwi.",
        "min": 0,
        "max": 250,
        "step": "any",
        "integer": False,
    },
    {
        "name": "hba1c_percent",
        "label": "HbA1c",
        "unit": "%",
        "hint": "Hemoglobina glikowana.",
        "min": 0,
        "max": 20,
        "step": "any",
        "integer": False,
    },
    {
        "name": "two_hour_glucose_mg_dl",
        "label": "Glukoza po 2 godzinach",
        "unit": "mg/dL",
        "hint": "Glukoza 2 godziny po obciążeniu.",
        "min": 0,
        "max": 500,
        "step": "any",
        "integer": False,
    },
    {
        "name": "age",
        "label": "Wiek",
        "unit": "lata",
        "hint": "Wiek w latach.",
        "min": 1,
        "max": 120,
        "step": "1",
        "integer": True,
    },
    {
        "name": "waist_circumference_cm",
        "label": "Obwód talii",
        "unit": "cm",
        "hint": "Obwód talii.",
        "min": 0,
        "max": 200,
        "step": "any",
        "integer": False,
    },
    {
        "name": "fasting_insulin_uIU_ml",
        "label": "Insulina na czczo",
        "unit": "μU/ml",
        "hint": "Insulina na czczo.",
        "min": 0,
        "max": 300,
        "step": "any",
        "integer": False,
    },
    {
        "name": "random_glucose_mg_dl",
        "label": "Glukoza przygodna",
        "unit": "mg/dL",
        "hint": "Glukoza o dowolnej porze.",
        "min": 0,
        "max": 500,
        "step": "any",
        "integer": False,
    },
]

EXAMPLES = {
    "niskie": {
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
    },
    "wysokie": {
        "fasting_glucose_mg_dl": 180,
        "insulin_resistance_index": 8,
        "bmi": 35,
        "systolic_bp": 150,
        "hba1c_percent": 8.5,
        "two_hour_glucose_mg_dl": 240,
        "age": 62,
        "waist_circumference_cm": 110,
        "fasting_insulin_uIU_ml": 25,
        "random_glucose_mg_dl": 200,
    },
}

LABELS = {field["name"]: field["label"] for field in FORM_FIELDS}


class FormError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def format_validation_error(exc: ValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        field_name = str(error["loc"][-1])
        label = LABELS.get(field_name, field_name)
        error_type = error.get("type")
        ctx = error.get("ctx") or {}
        if error_type == "greater_than":
            messages.append(f"{label}: wartość musi być większa od {ctx.get('gt')}.")
        elif error_type == "greater_than_equal":
            messages.append(f"{label}: minimalna wartość to {ctx.get('ge')}.")
        elif error_type == "less_than_equal":
            messages.append(f"{label}: maksymalna wartość to {ctx.get('le')}.")
        else:
            messages.append(f"{label}: niepoprawna wartość.")
    return " ".join(messages)


def parse_hyperparameters(raw: dict[str, str]) -> dict[str, float | int]:
    specs = [
        ("logreg_c", "C regresji logistycznej", 0.01, 100, False),
        ("forest_n_estimators", "Liczba drzew", 50, 400, True),
        ("forest_max_depth", "Maksymalna głębokość lasu", 2, 20, True),
    ]
    parsed: dict[str, float | int] = {}
    errors: list[str] = []
    for name, label, minimum, maximum, integer in specs:
        text = str(raw.get(name, "")).strip().replace(",", ".")
        if text == "":
            errors.append(f"Uzupełnij pole: {label}.")
            continue
        try:
            number = float(text)
        except ValueError:
            errors.append(f"Pole „{label}” musi być liczbą.")
            continue
        if integer and not number.is_integer():
            errors.append(f"Pole „{label}” musi być liczbą całkowitą.")
            continue
        if number < minimum or number > maximum:
            errors.append(f"{label}: dozwolony zakres to {minimum}–{maximum}.")
            continue
        parsed[name] = int(number) if integer else number
    if errors:
        raise FormError(" ".join(errors))
    return parsed


def parse_form(raw: dict[str, str]) -> PatientInput:
    parsed: dict[str, int | float] = {}
    errors: list[str] = []

    for field in FORM_FIELDS:
        name = field["name"]
        label = field["label"]
        text = str(raw.get(name, "")).strip().replace(",", ".")
        if text == "":
            errors.append(f"{label}: pusta wartość wyklucza osobę z analizy.")
            continue
        try:
            number = float(text)
        except ValueError:
            errors.append(f"Pole „{label}” musi być liczbą.")
            continue
        if number == 0:
            errors.append(f"{label}: wartość 0 wyklucza osobę z analizy.")
            continue
        if field["integer"] and not number.is_integer():
            errors.append(f"Pole „{label}” musi być liczbą całkowitą.")
            continue
        parsed[name] = int(number) if field["integer"] else number

    if errors:
        raise FormError(" ".join(errors))

    try:
        return PatientInput(**parsed)
    except ValidationError as exc:
        raise FormError(format_validation_error(exc)) from exc
