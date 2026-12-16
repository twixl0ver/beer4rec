# beer4rec

**Персональные рекомендации пива по истории оценок BeerAdvocate.**

Проектируем блок «Рекомендуем вам»: система ранжирует новые для пользователя сорта
по его предпочтениям. Основная гипотеза — превзойти выбранный неперсональный бейзлайн
(TopPop, TopRated, TopPositive или RecentPositive) по NDCG@10
на временной проверке по всему доступному каталогу.
Проверяем ALS, ItemKNN, EASE и CatBoost с персональными признаками и генератором кандидатов.
Аспектные оценки вкуса, аромата, внешнего вида и ощущения во рту — направление улучшения.

Учебный проект курса ML System Design. Текущий этап — **ДЗ4: сервис рекомендаций и нагрузочная проверка**.
См. [EDA](notebooks/beeradvocate_eda.ipynb),
[ноутбук моделей](notebooks/beeradvocate_models.ipynb) и
[дизайн-документ](docs/ml_system_design_doc.md), включая внедрение и результаты нагрузки.

По двум временным окнам выбран CatBoost с EASE-генератором. На повторном test
NDCG@10 — 0,07179 против 0,05683 у свежей популярности (+26,3%); при одинаковом
обновлении перед test — 0,08397 против 0,05379 (+56,1%). Каталог и пользователи
фиксированы; test уже изучали ранее, результаты требуют независимого подтверждения.

## Данные

[CSV-зеркало BeerAdvocate](https://www.kaggle.com/datasets/rdoume/beerreviews):
1 586 614 отзывов, 33 387 пользователей и 66 055 сортов. В файле есть общие и аспектные
оценки, даты, стиль, крепость и пивоварня; текстов отзывов нет.

Скачать и распаковать файл в `data/raw/beer_reviews.csv`.
Данные хранятся локально и исключены из Git. В ноутбуках сохранены результаты;
для пересчёта выберите ядро `.venv` и выполните все ячейки с чистого ядра.
Путь к CSV и seed заданы в начале ноутбука моделей, параметры — рядом с обучением.
Ноутбук идёт от первого сравнения ALS до проверки гипотез и итогового ранкера;
под таблицами кратко описаны выводы. CatBoost сохраняется в `models/hw3_experiments`
(вне Git); для повторного обучения задайте `RETRAIN = True`. Если сохранённых моделей
нет, они обучатся автоматически.

## Окружение и проверки

Нужны [uv](https://docs.astral.sh/uv/getting-started/installation/) и Python 3.12.
Зависимости зафиксированы в `uv.lock`; отсутствующий Python uv может установить автоматически.

```bash
uv sync --locked
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run --all-files
```

pre-commit проверяет Ruff, YAML, TOML, следы конфликтов, размер файлов и пробелы.
`--all-files` охватывает файлы, известные Git; новый файл до добавления в индекс
можно проверить через `uv run pre-commit run --files path/to/file`.

Применить исправления и форматирование:

```bash
uv run ruff check --fix .
uv run ruff format .
```

## Сервис

После выполнения ноутбука моделей экспортируйте артефакты и запустите API из корня проекта:

```bash
uv run python -m beer4rec.prepare
uv run uvicorn beer4rec.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Экспорт использует CSV и обновлённый CatBoost из ДЗ3; CatBoost повторно не обучается,
матрицы EASE/KNN и статистики пересчитываются.
Экспорт рассчитан на тот же CSV-снимок, что и ДЗ3.
Артефакты сохраняются в `models/serving` и загружаются один раз при старте.
Для повторного экспорта остановите сервис или укажите другую папку через `--output`;
путь загрузки задаётся переменной `BEER4REC_MODEL_DIR`.

Пример персональной выдачи с фильтрами:

```bash
curl --get http://127.0.0.1:8000/recommendations \
  --data-urlencode 'user_id=164' --data-urlencode 'k=10' \
  --data-urlencode 'style=American IPA' \
  --data-urlencode 'abv_min=5' --data-urlencode 'abv_max=8'
```

`user_id` — внутренний номер в отсортированном списке профилей после очистки;
у неизвестного пользователя или истории <10 оценок включается RecentPositive(730).
Ответ содержит сорта, баллы, режим и версию; баллы не являются прогнозом оценки.
`style` — точное название из каталога, при фильтре ABV сорта с неизвестной крепостью исключаются.
Проверить API можно в [Swagger UI](http://127.0.0.1:8000/docs), готовность — через `/health`.

В тестах сохранён top-20 из ноутбука для 30 пользователей с разной длиной истории.
Проверки требуют подготовленных артефактов:

```bash
uv run python -m unittest discover -s tests -v
```

Нагрузка запускается отдельным процессом; вместо `12345` подставьте PID Uvicorn из его лога:

```bash
uv run python -m beer4rec.load_test --pid 12345 --mode personal \
  --rate 10 --seconds 300 --output artifacts/hw4/personal_10rps
uv run python -m beer4rec.report
uv run python -m beer4rec.benchmark
```

Сырые замеры остаются в `artifacts/hw4`, таблица и график — в [reports/hw4](reports/hw4).
Сервис и генератор нагрузки в текущем измерении работают на одной машине.

## Структура

```text
beer4rec/
├── beer4rec/
│   ├── api.py
│   ├── recommender.py
│   ├── prepare.py
│   ├── load_test.py
│   ├── benchmark.py
│   └── report.py
├── docs/ml_system_design_doc.md
├── notebooks/
│   ├── beeradvocate_eda.ipynb
│   └── beeradvocate_models.ipynb
├── reports/hw4/
├── tests/
├── pyproject.toml
├── uv.lock
└── README.md
```
