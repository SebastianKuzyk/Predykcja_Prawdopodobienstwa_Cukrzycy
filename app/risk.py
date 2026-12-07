from dataclasses import dataclass


@dataclass(frozen=True)
class Risk:
    level: str
    label: str
    color: str
    badge: str
    bar: str


def probability_percent(probability: float) -> float:
    return round(probability * 100, 1)


def describe_risk(probability: float) -> Risk:
    """Progi są liczone od wartości pokazanej na wskaźniku, zaokrąglonej do 0,1%."""
    percent = probability_percent(probability)
    if percent < 20:
        return Risk("minimalne", "Minimalne ryzyko", "#2563eb", "risk-minimalne", "risk-bar-minimalne")
    if percent < 40:
        return Risk("niskie", "Niskie ryzyko", "#15803d", "risk-niskie", "risk-bar-niskie")
    if percent < 60:
        return Risk("srednie", "Średnie ryzyko", "#ea580c", "risk-srednie", "risk-bar-srednie")
    if percent < 80:
        return Risk("duze", "Duże ryzyko", "#fca5a5", "risk-duze", "risk-bar-duze")
    return Risk("wysokie", "Wysokie ryzyko", "#7f1d1d", "risk-wysokie", "risk-bar-wysokie")


def classification_label(prediction: int) -> str:
    if prediction == 1:
        return "Klasyfikacja przy progu 50%: wynik dodatni (cukrzyca)."
    return "Klasyfikacja przy progu 50%: wynik ujemny (brak cukrzycy)."
