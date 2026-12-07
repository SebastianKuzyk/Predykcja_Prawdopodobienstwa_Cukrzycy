# System predykcji zachorowania na cukrzycę

Aplikacja liczy prawdopodobieństwo cukrzycy na podstawie parametrów zdrowotnych, pokazuje wskaźnik ryzyka i zapisuje każde zapytanie w SQLite.

Dane wejściowe modelu to plik `diabetes_dataset.csv`. Model wykrywa cukrzycę (`diabetes_status`) i nie rozróżnia jej typu. Używa 10 pomiarów: glukozy na czczo, wskaźnika insulinooporności, BMI, ciśnienia skurczowego, HbA1c, glukozy po 2 godzinach, wieku, obwodu talii, insuliny na czczo i glukozy przygodnej. Osoba z zerem albo z pustą komórką w którejkolwiek z tych kolumn jest usuwana.

## Stack

- Python 3.11 (obraz Dockera; lokalnie wystarczy 3.11+)
- FastAPI
- HTML5 i Bootstrap 5
- SQLite
- scikit-learn
- SHAP
- Docker

## Uruchomienie lokalne

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --reload-dir app
```

Aplikacja jest pod adresem http://localhost:8000.

Przy pierwszym starcie, gdy brakuje pliku modelu, trening uruchamia się sam. Żeby przeliczyć model od nowa:

```powershell
python -m app.ml
```

Testy:

```powershell
pytest
```

## Docker

Obraz jest na Docker Hubie: [skuzyk/predykcja-cukrzycy](https://hub.docker.com/r/skuzyk/predykcja-cukrzycy).

Pobranie i uruchomienie:

```powershell
docker pull skuzyk/predykcja-cukrzycy
docker run --rm -p 8000:8000 -v ${PWD}/data:/app/data skuzyk/predykcja-cukrzycy
```

Aplikacja jest pod adresem http://localhost:8000. Katalog `data` na hoście trzyma historię zapytań.

Żeby zbudować obraz z tego repozytorium zamiast go pobierać:

```powershell
docker compose up --build
```

## Struktura

```text
app/
  main.py         trasy stron i API
  ml.py           trening, porównanie modeli, SHAP
  csv_io.py       wczytywanie i zapis CSV
  service.py      zapis i odczyt historii
  db_models.py    tabela predictions
  database.py     połączenie SQLite
  schemas.py      walidacja danych
  forms.py        pola formularza
  risk.py         progi wskaźnika ryzyka
  templates/      widoki HTML
  static/         style
diabetes_dataset.csv  dane treningowe
Dockerfile
docker-compose.yml
```

## Model

Potok: usunięcie osób z zerem albo z pustą komórką w wybranej cesze, standaryzacja, a potem regresja logistyczna albo las losowy.

Zero albo pusta komórka w którejkolwiek z 10 cech usuwa osobę, także gdy w pliku zero oznacza tylko brak pomiaru. Takich wartości nie uzupełnia mediana.

Oba algorytmy są oceniane na podziale 80/20 (`random_state=42`) i w 5-krotnej walidacji krzyżowej. Metryki to dokładność, precyzja, czułość, F1 i ROC AUC. Do predykcji służy model z wyższym ROC AUC z walidacji krzyżowej, nauczony ponownie na całym pliku. Hiperparametry (C, liczba drzew, maksymalna głębokość) ustawia się na stronie głównej. Wyniki są w `models/metrics.json`.

Pojedyncze zapytanie z formularza dostaje wyjaśnienie SHAP: które cechy podniosły, a które obniżyły wynik modelu.

Nowe przypadki można dodać formularzem albo plikiem CSV. Historia i podzbiór wysokiego ryzyka (prawdopodobieństwo co najmniej 50%) pobierają się jako CSV.

## API

- `POST /api/predict` — predykcja i zapis
- `GET /api/predictions` — historia
- `GET /api/predictions.csv` — historia jako CSV
- `GET /api/predictions.csv?subset=wysokie` — podzbiór wysokiego ryzyka
- `GET /api/health` — stan aplikacji
- `GET /docs` — dokumentacja interaktywna

Przykład:

```powershell
Invoke-RestMethod http://localhost:8000/api/predict -Method Post -ContentType "application/json" -Body '{"fasting_glucose_mg_dl":90,"insulin_resistance_index":1.5,"bmi":24,"systolic_bp":120,"hba1c_percent":5.2,"two_hour_glucose_mg_dl":130,"age":35,"waist_circumference_cm":80,"fasting_insulin_uIU_ml":8,"random_glucose_mg_dl":110}'
```

Wszystkie zapytania trafiają do jednej lokalnej bazy. Ta wersja nie ma kont użytkowników.
