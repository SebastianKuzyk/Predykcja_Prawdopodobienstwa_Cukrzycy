import pytest

from app.csv_io import parse_patients_csv
from app.forms import EXAMPLES, FORM_FIELDS, FormError, parse_form, parse_hyperparameters
from app.ml import FEATURES
from app.risk import describe_risk
from app.schemas import PatientInput


def test_risk_bands():
    assert describe_risk(0.199).level == "minimalne"
    assert describe_risk(0.20).level == "niskie"
    assert describe_risk(0.399).level == "niskie"
    assert describe_risk(0.40).level == "srednie"
    assert describe_risk(0.599).level == "srednie"
    assert describe_risk(0.60).level == "duze"
    assert describe_risk(0.799).level == "duze"
    assert describe_risk(0.80).level == "wysokie"
    assert describe_risk(0.80).label == "Wysokie ryzyko"


def test_form_fields_match_model():
    schema = PatientInput.model_json_schema()["properties"]
    assert set(schema) == {field["name"] for field in FORM_FIELDS}
    for field in FORM_FIELDS:
        prop = schema[field["name"]]
        assert prop["exclusiveMinimum"] == 0
        assert prop["maximum"] == field["max"]


def test_feature_names_match_dataset_order():
    patient = PatientInput(**EXAMPLES["niskie"])
    PatientInput(**EXAMPLES["wysokie"])
    assert list(patient.to_features()) == FEATURES


def _sample_form(**overrides: str) -> dict[str, str]:
    values = {name: str(value) for name, value in EXAMPLES["niskie"].items()}
    values.update(overrides)
    return values


def test_zero_excludes_person():
    with pytest.raises(FormError, match="wyklucza osobę"):
        parse_form(_sample_form(bmi="0"))


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Glukoza na czczo" in response.text
    assert "HbA1c" in response.text
    assert "Oblicz ryzyko" in response.text
    assert "Las losowy" in response.text
    assert "walidacji krzyżowej" in response.text
    assert "Hiperparametry" in response.text


def test_form_requires_fields(client):
    response = client.post("/", data={"age": ""})
    assert response.status_code == 400
    assert "pusta wartość wyklucza osobę" in response.text


def test_csv_empty_is_skipped():
    header = ",".join(FEATURES)
    text = header + "\n60,0.15,,110,4.8,120,30,75,6,100\n"
    patients, messages = parse_patients_csv(text)
    assert patients == []
    assert messages
    assert "wyklucza osobę" in messages[0]


def test_comma_decimal_and_history(client):
    payload = _sample_form(bmi="28,5")
    response = client.post("/", data=payload)
    assert response.status_code == 200
    assert "Wynik predykcji" in response.text
    assert "Wpływ cech (SHAP)" in response.text

    history = client.get("/historia")
    assert history.status_code == 200
    assert "28.5" in history.text
    assert "Glukoza na czczo" in history.text


def test_api_examples_are_ordered(client):
    low = client.post("/api/predict", json=EXAMPLES["niskie"])
    high = client.post("/api/predict", json=EXAMPLES["wysokie"])
    assert low.status_code == 200
    assert high.status_code == 200
    assert 0 <= low.json()["probability"] <= 1
    assert low.json()["probability"] < high.json()["probability"]

    history = client.get("/api/predictions")
    assert history.status_code == 200
    assert len(history.json()) >= 2


def test_api_rejects_out_of_range(client):
    payload = dict(EXAMPLES["niskie"])
    payload["age"] = 0
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_hyperparameters_reject_out_of_range():
    with pytest.raises(FormError):
        parse_hyperparameters(
            {"logreg_c": "0", "forest_n_estimators": "200", "forest_max_depth": "6"}
        )


def test_csv_zero_is_skipped():
    header = ",".join(FEATURES)
    text = header + "\n60,0.15,0,110,4.8,120,30,75,6,100\n"
    patients, messages = parse_patients_csv(text)
    assert patients == []
    assert messages
    assert "wyklucza osobę" in messages[0]


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_csv_upload_and_export(client):
    header = ",".join(FEATURES)
    low = ",".join(str(EXAMPLES["niskie"][name]) for name in FEATURES)
    high = ",".join(str(EXAMPLES["wysokie"][name]) for name in FEATURES)
    zero = ",".join("0" if name == "bmi" else str(EXAMPLES["niskie"][name]) for name in FEATURES)
    body = f"{header}\n{low}\n{high}\n{zero}\n"
    response = client.post("/csv", files={"file": ("przypadki.csv", body, "text/csv")})
    assert response.status_code == 200
    assert "Zapisano 2 wiersze" in response.text
    assert "Wiersz 4" in response.text

    exported = client.get("/api/predictions.csv")
    assert exported.status_code == 200
    assert "text/csv" in exported.headers["content-type"]
    assert "fasting_glucose_mg_dl" in exported.text

    subset = client.get("/api/predictions.csv?subset=wysokie")
    assert subset.status_code == 200
    assert "probability" in subset.text
