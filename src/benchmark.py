"""Compare identical requests under a fixed-rate loopback HTTP load."""
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
from statistics import median
from threading import Thread
from time import perf_counter, sleep
import tracemalloc

import numpy as np
import psutil

from src.features import feature_vector
from src.service import http_server, predict_one


def model_run(service, rows):
    vectors = [feature_vector(row, service.store) for row in rows]
    for values in vectors:
        predict_one(service.bundle, values)
    times = []
    for _ in range(3):
        for values in vectors:
            start = perf_counter()
            predict_one(service.bundle, values)
            times.append((perf_counter() - start) * 1000)
    tracemalloc.start()
    try:
        for values in vectors:
            predict_one(service.bundle, values)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return times, peak


def load_run(service, rows, cfg):
    n, rate = cfg["requests_per_repeat"], cfg["requests_per_s"]
    payloads = [json.dumps(row).encode() for row in rows[:n]]
    with http_server(service) as server, ThreadPoolExecutor(max_workers=8) as pool:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_port

        def call(index, scheduled=None):
            start = perf_counter()
            with closing(HTTPConnection("127.0.0.1", port, timeout=2)) as client:
                client.request("POST", "/predict", payloads[index], {"Content-Type": "application/json"})
                response = client.getresponse()
                response.read()
            ended = perf_counter()
            return {"index": index, "status": response.status, "http_ms": (ended - start) * 1000,
                    "from_schedule_ms": (ended - scheduled) * 1000 if scheduled is not None else None,
                    "start_offset_s": start - scheduled if scheduled is not None else None,
                    "ended_monotonic_s": ended}

        try:
            for i in range(cfg["warmup"]):
                call(i % len(payloads))
            start = perf_counter()
            futures = []
            for i in range(n):
                arrival = start + i / rate
                sleep(max(0, arrival - perf_counter()))
                futures.append(pool.submit(call, i, arrival))
            measurements = [future.result() for future in futures]
        finally:
            server.shutdown()
            thread.join()
    total = max(n / rate, max(row["ended_monotonic_s"] for row in measurements) - start)
    return measurements, {"offered_rps": n / total,
                          "successful_rps": sum(r["status"] == 200 for r in measurements) / total,
                          "duration_s": total}


def statistics(samples):
    return {"median_ms": median(samples), "p95_ms": float(np.quantile(samples, .95))}


def compare(services, rows, config, paths, out):
    raw, model_raw, trials = [], [], {name: [] for name in services}
    names = list(services)
    for repeat in range(config["repeats"]):
        for name in (names if repeat % 2 == 0 else names[::-1]):
            series, trial = load_run(services[name], rows, config)
            trials[name].append(trial)
            raw.extend({"variant": name, "repeat": repeat + 1, **sample} for sample in series)
    summary = {}
    for name, service in services.items():
        timings, peak = model_run(service, rows[:120])
        model_raw.extend({"variant": name, "call": i, "model_ms": value}
                         for i, value in enumerate(timings))
        subset = [r for r in raw if r["variant"] == name]
        summary[name] = {
            "http": statistics([r["http_ms"] for r in subset]),
            "from_schedule": statistics([r["from_schedule_ms"] for r in subset]),
            "model": statistics(timings),
            "model_python_peak_bytes": peak,
            "bundle_bytes": (paths[name] / "bundle.joblib").stat().st_size,
            "errors": sum(r["status"] != 200 for r in subset),
            "n": len(subset), "trials": trials[name],
        }
    for filename, rows in (("http_raw.csv", raw), ("model_raw.csv", model_raw)):
        with (out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return {"config": config, "process_rss_bytes": psutil.Process().memory_info().rss,
            "variants": summary}
