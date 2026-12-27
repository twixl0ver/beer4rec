"""Таблица и график нагрузки из сохранённых результатов."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__":
    source = Path("artifacts/hw4")
    output = Path("reports/hw4")
    output.mkdir(parents=True, exist_ok=True)
    results = [json.loads(path.read_text()) for path in sorted(source.glob("*.json"))]
    frame = pd.DataFrame(results).sort_values(["offered_rps", "mode"])
    (output / "load_results.json").write_text(frame.to_json(orient="records", indent=2) + "\n")
    columns = ["mode", "offered_rps", "completed_rps", "p95_ms", "p99_ms", "failed", "peak_rss_mb"]
    frame[columns].to_csv(output / "load_results.csv", index=False)
    labels = frame["mode"] + "\n" + frame.offered_rps.astype(int).astype(str) + " req/s"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    axes[0].bar(labels, frame.p95_ms, label="p95")
    axes[0].axhline(200, color="tab:red", linestyle="--", label="Цель: 200 мс")
    axes[0].set_ylabel("Время ответа, мс (логарифмическая шкала)")
    axes[0].set_yscale("log")
    axes[0].legend()
    x = range(len(frame))
    axes[1].bar([i - 0.18 for i in x], frame.offered_rps, width=0.36, label="Задано")
    axes[1].bar([i + 0.18 for i in x], frame.completed_rps, width=0.36, label="Завершено")
    axes[1].set_xticks(list(x), labels)
    axes[1].set_ylabel("Запросов в секунду")
    axes[1].legend()
    fig.savefig(output / "load.png", dpi=150)
    print(frame[columns].round(2).to_string(index=False))
