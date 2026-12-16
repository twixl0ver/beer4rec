import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from scipy.sparse import load_npz


def top_items(items, scores, k):
    return items[np.lexsort((items, -scores))[:k]]


class Recommender:
    def __init__(self, path):
        path = Path(path)
        self.manifest = json.loads((path / "manifest.json").read_text())
        with np.load(path / "arrays.npz") as arrays:
            self.data = {name: arrays[name] for name in arrays.files}
        self.catalog = pd.read_csv(path / "catalog.csv", keep_default_na=False).set_index("i")
        self.catalog["beer_abv"] = pd.to_numeric(self.catalog.beer_abv, errors="coerce")
        self.ease = np.load(path / "ease.npy", mmap_mode="r")
        self.knn = load_npz(path / "knn.npz")
        self.history = load_npz(path / "history.npz")
        self.recent = load_npz(path / "recent.npz")
        self.brewery_all = load_npz(path / "brewery_all.npz")
        self.brewery_positive = load_npz(path / "brewery_positive.npz")
        self.ranker = CatBoostRanker().load_model(str(path / "ranker.cbm"))
        self.core_position = np.full(len(self.data["catalog"]), -1, dtype=int)
        self.core_position[self.data["core"]] = np.arange(len(self.data["core"]))
        self.abv = self.catalog.beer_abv.reindex(range(len(self.core_position))).to_numpy()

    def candidates(self, user_id, style, abv_min, abv_max):
        allowed = self.data["catalog"].copy()
        if user_id < self.history.shape[0]:
            allowed[self.history[user_id].indices] = False
        if style is not None:
            allowed[self.catalog.index] &= self.catalog.beer_style.eq(style).to_numpy()
        if abv_min is not None:
            allowed &= self.abv >= abv_min
        if abv_max is not None:
            allowed &= self.abv <= abv_max
        return np.flatnonzero(allowed)

    def features(self, u, items, ease, knn):
        d = self.data
        style, brewery = d["item_style"][items], d["item_brewery"][items]
        core = self.core_position[items]
        total = max(d["user_count"][u], 1)
        style_count, style_positive = d["style_all"][u, style], d["style_positive"][u, style]
        brewery_count = self.brewery_all[u, brewery].toarray().ravel()
        brewery_positive = self.brewery_positive[u, brewery].toarray().ravel()
        preference = (style_positive + 20 * d["style_prior"][style]) / (
            d["user_positive_count"][u] + 20
        )
        ease_score = np.where(core >= 0, ease[np.maximum(core, 0)], 0)
        result = pd.DataFrame(
            {
                "log_count": np.log1p(d["item_count"][items]),
                "log_positive": np.log1p(d["pop"][items]),
                "log_recent90": np.log1p(d["recent90"][items]),
                "log_recent365": np.log1p(d["recent365"][items]),
                "mean_rating": d["item_mean"][items],
                "positive_rate": d["item_positive_rate"][items],
                "item_last_days": np.log1p(d["item_last_days"][items]),
                "item_age_days": np.log1p(d["item_age_days"][items]),
                "user_count": np.log1p(total),
                "user_mean": d["user_mean"][u],
                "user_positive_rate": d["user_positive_count"][u] / total,
                "user_last_days": np.log1p(d["user_last_days"][u]),
                "style_count": np.log1p(style_count),
                "style_preference": preference,
                "style_lift": preference / d["style_prior"][style],
                "style_recent_share": (d["style_recent"][u, style] + 20 * d["style_prior"][style])
                / (d["style_recent"][u].sum() + 20),
                "style_positive_rate": (style_positive + 2) / (style_count + 4),
                "style_exhaustion": style_count / np.maximum(d["style_items"][style], 1),
                "brewery_count": np.log1p(brewery_count),
                "brewery_positive_rate": (brewery_positive + 2) / (brewery_count + 4),
                "brewery_exhaustion": brewery_count / np.maximum(d["brewery_items"][brewery], 1),
                "ease": ease_score,
                "ease_normalized": np.maximum(ease_score, 0) / max(ease.max(), 1e-8),
                "knn": np.where(core >= 0, knn[np.maximum(core, 0)], 0),
            }
        ).astype(np.float32)
        result["style"], result["brewery"] = style.astype(str), brewery.astype(str)
        return result

    def recommend(self, user_id, k=10, style=None, abv_min=None, abv_max=None):
        items = self.candidates(user_id, style, abv_min, abv_max)
        personal = user_id < len(self.data["user_count"]) and self.data["user_count"][user_id] >= 10
        mode = "personal" if personal else "baseline"
        if personal and len(items):
            ease = np.asarray(self.recent[user_id] @ self.ease).ravel()
            knn = (self.recent[user_id] @ self.knn).toarray().ravel()
            scores = 0.1 * self.data["baseline_norm"].copy()
            scores[self.data["core"]] += 0.9 * np.maximum(ease, 0) / max(ease.max(), 1e-8)
            items = top_items(items, scores[items], 1000)
            frame = self.features(user_id, items, ease, knn)
            scores = self.ranker.predict(frame, thread_count=1)
        else:
            scores = self.data["recent730"][items]
        order = np.lexsort((items, -scores))[:k]
        beers = []
        for item, score in zip(items[order], scores[order], strict=True):
            row = self.catalog.loc[item]
            beers.append(
                dict(
                    beer_id=int(row.beer_beerid),
                    name=row.beer_name,
                    style=row.beer_style,
                    abv=None if pd.isna(row.beer_abv) else float(row.beer_abv),
                    score=float(score),
                )
            )
        return dict(user_id=user_id, mode=mode, version=self.manifest["version"], items=beers)
