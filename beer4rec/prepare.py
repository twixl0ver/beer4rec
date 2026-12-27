"""Экспорт снимка train + validation для модели из ДЗ3."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.sparse import csr_matrix, diags, save_npz
from threadpoolctl import threadpool_limits


def read_reviews(path):
    frame = pd.read_csv(path, keep_default_na=False)
    scores = [f"review_{s}" for s in ("overall", "aroma", "appearance", "palate", "taste")]
    frame["review_profilename"] = frame["review_profilename"].str.strip()
    frame[scores] = frame[scores].apply(pd.to_numeric, errors="coerce")
    valid = frame["review_profilename"].ne("") & frame[scores].gt(0).all(axis=1)
    valid &= frame[scores].le(5).all(axis=1)
    frame = frame.loc[valid].sort_values("review_time", kind="stable")
    frame = frame.drop_duplicates(["review_profilename", "beer_beerid"]).copy()
    frame["u"] = pd.Categorical(frame["review_profilename"]).codes
    frame["i"] = pd.Categorical(frame["beer_beerid"]).codes
    frame["s"] = pd.Categorical(frame["beer_style"]).codes
    frame["b"] = pd.Categorical(frame["brewery_id"]).codes
    return frame.rename(columns={"review_time": "t", "review_overall": "r"})


def ease_weights(x):
    gram = (x.T @ x).toarray().astype(np.float64)
    gram.flat[:: len(gram) + 1] += 500
    factor = linalg.cho_factor(gram, overwrite_a=True, check_finite=False)
    inverse = linalg.cho_solve(factor, np.eye(len(gram)), check_finite=False)
    weights = -inverse / np.diag(inverse)[None, :]
    np.fill_diagonal(weights, 0)
    return weights.astype(np.float32)


def knn_weights(x):
    activity = np.asarray(x.sum(axis=1)).ravel()
    weighted = diags(1 / np.sqrt(np.maximum(activity, 1))) @ x
    similarity = (x.T @ weighted).toarray().astype(np.float32)
    diagonal = np.diag(similarity).copy()
    similarity /= np.sqrt(diagonal[:, None] * diagonal[None, :]) + 10
    np.fill_diagonal(similarity, 0)
    indices = np.argpartition(similarity, -200, axis=1)[:, -200:]
    values = np.take_along_axis(similarity, indices, axis=1)
    result = csr_matrix(
        (values.ravel(), (np.repeat(np.arange(len(similarity)), 200), indices.ravel())),
        shape=similarity.shape,
    )
    result.eliminate_zeros()
    return result


def matrix(rows, column, shape, values=None):
    values = np.ones(len(rows)) if values is None else values
    return csr_matrix((values, (rows.u, rows[column])), shape=shape)


def aggregate_features(past, positive, history, likes, cutoff):
    shape = history.shape
    pop = np.asarray(likes.sum(axis=0)).ravel()

    count = np.asarray(history.sum(axis=0)).ravel()
    user_count = np.diff(history.indptr)
    user_positive = np.diff(likes.indptr)
    arrays = dict(
        baseline_norm=np.log1p(pop) / np.log1p(pop.max()),
        item_count=count,
        pop=pop,
        item_mean=(np.bincount(past.i, weights=past.r, minlength=shape[1]) + 20 * past.r.mean())
        / (count + 20),
        item_positive_rate=(pop + 20 * (past.r >= 4).mean()) / (count + 20),
        user_count=user_count,
        user_positive_count=user_positive,
        user_mean=np.bincount(past.u, weights=past.r, minlength=shape[0])
        / np.maximum(user_count, 1),
    )
    for days in (90, 365, 730):
        values = np.exp2(-(cutoff - positive.t.to_numpy()) / (86400 * days))
        arrays[f"recent{days}"] = np.bincount(positive.i, weights=values, minlength=shape[1])
    for name, group, size, reduction in (
        ("item_last_days", "i", shape[1], "max"),
        ("item_age_days", "i", shape[1], "min"),
        ("user_last_days", "u", shape[0], "max"),
    ):
        times = past.groupby(group).t.agg(reduction).reindex(range(size), fill_value=cutoff)
        arrays[name] = (cutoff - times.to_numpy()) / 86400
    return arrays


def export(csv, model, output):
    with csv.open("rb") as source:
        csv_sha = hashlib.file_digest(source, "sha256").hexdigest()
    # Числовые индексы должны совпадать с обучением CatBoost.
    if csv_sha != "951e688265643b7265d62f0b522f45aae80b10cfdba4016972231a0adb9afe26":
        raise ValueError("CSV отличается от данных обучения CatBoost")
    frame = read_reviews(csv)
    catalog_cutoff = int(frame.t.iloc[len(frame) * 80 // 100])
    cutoff = int(frame.t.iloc[len(frame) * 90 // 100])
    past = frame.loc[frame.t < cutoff]
    positive = past.loc[past.r >= 4]
    shape = (int(frame.u.max()) + 1, int(frame.i.max()) + 1)

    history = matrix(past, "i", shape)
    likes = matrix(positive, "i", shape)
    pop = np.asarray(likes.sum(axis=0)).ravel()
    core = np.lexsort((np.arange(shape[1]), -pop))[:6000]
    x = likes[:, core].astype(np.float32)
    recent_values = np.exp2(-(cutoff - positive.t.to_numpy()) / (86400 * 180))
    recent = matrix(positive, "i", shape, recent_values)[:, core].astype(np.float32)
    catalog = np.zeros(shape[1], dtype=bool)
    catalog[frame.loc[frame.t < catalog_cutoff, "i"].unique()] = True
    meta = past.drop_duplicates("i").set_index("i").reindex(range(shape[1]), fill_value=-1)
    arrays = aggregate_features(past, positive, history, likes, cutoff)
    arrays.update(
        catalog=catalog,
        core=core,
        item_style=meta.s.to_numpy(),
        item_brewery=meta.b.to_numpy(),
    )
    output.mkdir(parents=True, exist_ok=True)
    for column, label in (("s", "style"), ("b", "brewery")):
        width = int(frame[column].max()) + 1
        arrays[f"{label}_items"] = np.bincount(meta.loc[catalog, column], minlength=width)
        all_counts = matrix(past, column, (shape[0], width))
        positive_counts = matrix(positive, column, (shape[0], width))
        if label == "style":
            arrays["style_all"] = all_counts.toarray().astype(np.float32)
            arrays["style_positive"] = positive_counts.toarray().astype(np.float32)
            values = np.exp2(-(cutoff - past.t.to_numpy()) / (86400 * 180))
            arrays["style_recent"] = (
                matrix(past, column, (shape[0], width), values).toarray().astype(np.float32)
            )
            prior = arrays["style_positive"].sum(axis=0) + 1
            arrays["style_prior"] = prior / prior.sum()
        else:
            save_npz(output / "brewery_all.npz", all_counts)
            save_npz(output / "brewery_positive.npz", positive_counts)
    save_npz(output / "history.npz", history)
    save_npz(output / "recent.npz", recent)
    with threadpool_limits(limits=4, user_api="blas"):
        np.save(output / "ease.npy", np.ascontiguousarray(ease_weights(x)))
        save_npz(output / "knn.npz", knn_weights(x))
    np.savez_compressed(output / "arrays.npz", **arrays)
    columns = ["beer_beerid", "beer_name", "beer_style", "brewery_name"]
    catalog_frame = meta.loc[catalog, columns].copy()
    abv = pd.to_numeric(past.beer_abv, errors="coerce").groupby(past.i).first()
    catalog_frame["beer_abv"] = abv.reindex(catalog_frame.index)
    catalog_frame.to_csv(output / "catalog.csv", index_label="i")
    shutil.copyfile(model, output / "ranker.cbm")
    with model.open("rb") as source:
        model_sha = hashlib.file_digest(source, "sha256").hexdigest()
    manifest = dict(
        version=f"hw4-{cutoff}-{model_sha[:8]}",
        cutoff=cutoff,
        catalog_cutoff=catalog_cutoff,
        csv_sha256=csv_sha,
        model_sha256=model_sha,
        users=shape[0],
        items=int(catalog.sum()),
        model="CatBoost 300 / EASE 500 / recent 180d / popularity 0.1",
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/beer_reviews.csv"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/hw3_experiments/updated-CatBoost-personal-d6.cbm"),
    )
    parser.add_argument("--output", type=Path, default=Path("models/serving"))
    args = parser.parse_args()
    export(args.csv, args.model, args.output)
