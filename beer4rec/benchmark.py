"""Профиль этапов выдачи без HTTP; не заменяет нагрузочный тест."""

import cProfile
import json
import pstats
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from beer4rec.recommender import Recommender

if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        engine = Recommender("models/serving")
        users = np.flatnonzero(engine.data["user_count"] >= 10)
        users = np.random.default_rng(42).choice(users, 100, replace=False)
        engine.recommend(int(users[0]))
        profile = cProfile.Profile()
        profile.enable()
        for user in users:
            engine.recommend(int(user))
        profile.disable()
    stats = pstats.Stats(profile).stats
    stages = {
        "Вся выдача без HTTP": "recommend",
        "Фильтры и маска истории": "candidates",
        "Баллы EASE и KNN": "__matmul__",
        "Сортировка пула": "top_items",
        "Признаки": "features",
        "CatBoost": "predict",
    }
    means = {
        stage: sum(value[3] for key, value in stats.items() if key[2] == function)
        * 1000
        / len(users)
        for stage, function in stages.items()
    }
    output = Path("reports/hw4")
    output.mkdir(parents=True, exist_ok=True)
    (output / "stages.json").write_text(json.dumps(means, ensure_ascii=False, indent=2) + "\n")
    print(pd.Series(means, name="среднее, мс").round(2))
