"""Нагрузка с заданной частотой запросов; запускать отдельным процессом от сервиса."""

import argparse
import asyncio
import json
import platform
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import psutil


async def run(args):
    process = psutil.Process(args.pid)
    with np.load(args.models / "arrays.npz") as data:
        counts = data["user_count"]
    personal = np.flatnonzero(counts >= 10)
    short = np.flatnonzero((counts > 0) & (counts < 10))
    rng = np.random.default_rng(42)
    users = rng.choice(personal, max(int(args.rate * args.seconds), 1))
    if args.mode == "baseline":
        users = rng.choice(short, len(users))
    elif args.mode == "mixed":
        users[::5] = rng.choice(short, len(users[::5]))
    rows, memory = [], []
    slots = asyncio.Semaphore(16)
    started = time.perf_counter()
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
    async with httpx.AsyncClient(base_url=args.url, timeout=30, limits=limits) as client:
        for u in users[:10]:
            response = await client.get("/recommendations", params={"user_id": int(u)})
            response.raise_for_status()

        async def request(number, user):
            due = started + number / args.rate
            await asyncio.sleep(max(0, due - time.perf_counter()))
            sent = time.perf_counter()
            status, error, mode = 0, "", ""
            try:
                async with slots:
                    response = await client.get("/recommendations", params={"user_id": int(user)})
                status = response.status_code
                if status == 200:
                    mode = response.json()["mode"]
            except httpx.HTTPError as exc:
                error = type(exc).__name__
            finished = time.perf_counter()
            rows.append(
                dict(
                    request=number,
                    user_id=int(user),
                    mode=mode,
                    status=status,
                    error=error,
                    latency_ms=(finished - sent) * 1000,
                    scheduled_latency_ms=(finished - due) * 1000,
                )
            )
            memory.append(process.memory_info().rss / 1024**2)

        started = time.perf_counter()
        server_cpu = sum(process.cpu_times()[:2])
        generator_cpu = time.process_time()
        await asyncio.gather(*(request(n, u) for n, u in enumerate(users)))
    elapsed = time.perf_counter() - started
    frame = pd.DataFrame(rows).sort_values("request")
    summary = dict(
        mode=args.mode,
        offered_rps=args.rate,
        connections=16,
        duration_s=args.seconds,
        requests=len(frame),
        elapsed_s=elapsed,
        completed_rps=len(frame) / elapsed,
        p50_ms=frame.latency_ms.quantile(0.5),
        p95_ms=frame.latency_ms.quantile(0.95),
        p99_ms=frame.latency_ms.quantile(0.99),
        scheduled_p95_ms=frame.scheduled_latency_ms.quantile(0.95),
        failed=int((frame.status != 200).sum()),
        http_5xx=int((frame.status >= 500).sum()),
        peak_rss_mb=max(memory),
        server_cpu_s=sum(process.cpu_times()[:2]) - server_cpu,
        generator_cpu_s=time.process_time() - generator_cpu,
        python=platform.python_version(),
        machine=platform.machine(),
        platform=platform.platform(),
        cpu_count=psutil.cpu_count(),
        ram_gb=psutil.virtual_memory().total / 1024**3,
        model_version=json.loads((args.models / "manifest.json").read_text())["version"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output.with_suffix(".csv"), index=False)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--pid", type=int, required=True, help="PID процесса uvicorn")
    parser.add_argument("--rate", type=float, default=10)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--mode", choices=["personal", "baseline", "mixed"], default="mixed")
    parser.add_argument("--models", type=Path, default=Path("models/serving"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hw4/load"))
    args = parser.parse_args()
    if args.rate <= 0 or args.seconds <= 0:
        parser.error("rate и seconds должны быть положительными")
    asyncio.run(run(args))
