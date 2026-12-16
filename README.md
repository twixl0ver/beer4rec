# beer4rec

**Персональные рекомендации пива по истории оценок BeerAdvocate.**

Проектируем блок «Рекомендуем вам»: система ранжирует новые для пользователя сорта
по его предпочтениям. Основная гипотеза — превзойти выбранный неперсональный бейзлайн
(TopPop, TopRated, TopPositive или RecentPositive) по NDCG@10
на временной проверке по всему доступному каталогу.
Проверяем ALS, ItemKNN, EASE и CatBoost с персональными признаками и генератором кандидатов.
Аспектные оценки вкуса, аромата, внешнего вида и ощущения во рту — направление улучшения.

Учебный проект курса ML System Design. Текущий этап — **ДЗ3: обучение и сравнение моделей**.
См. [EDA](notebooks/beeradvocate_eda.ipynb),
[ноутбук моделей](notebooks/beeradvocate_models.ipynb) и
[дизайн-документ с планом пилота](docs/ml_system_design_doc.md).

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

## Структура

```text
beer4rec/
├── docs/ml_system_design_doc.md
├── notebooks/beeradvocate_eda.ipynb
├── notebooks/beeradvocate_models.ipynb
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```
