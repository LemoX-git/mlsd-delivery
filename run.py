"""Run the full ETA project, a smoke experiment, or the loopback HTTP server."""
import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from src.benchmark import compare, load_run, statistics
from src.data import make_data, write_data
from src.features import FeatureStore, feature_vector
from src.replay import replay
from src.service import Service, digest, http_server, load_bundle, predict_one, save_bundle
from src.tables import render_tables
from src.train import bundle, conformal, evaluate, predictions, split, train_ladder, train_model


ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def fingerprint(paths):
    return sha256("".join(digest(path) for path in paths).encode()).hexdigest()


def retrain(data, store, epoch, train, incumbent, configuration, versions, output, load_cfg):
    data_version, code_version = versions
    cutoff = configuration["update"]["cutoff_day"]
    start, stop = configuration["periods"]["replay"]
    gate_end = configuration["update"]["gate_end_day"]
    fresh = split(data, store, epoch, (start, cutoff), cutoff)
    gate = split(data, store, epoch, (cutoff, gate_end), stop)
    use_cal = fresh["day"] >= np.unique(fresh["day"])[-2]
    model = train_model("linear", {
        "x": np.concatenate((train["x"], fresh["x"][~use_cal])),
        "y": np.concatenate((train["y"], fresh["y"][~use_cal])),
    })
    radius = conformal(fresh["y"][use_cal], predictions(model, fresh["x"][use_cal]),
                       configuration["interval_level"])
    candidate = bundle(model, radius, "eta-v3", data_version, code_version, optimize=True)
    artifact = save_bundle(candidate, output / "artifacts")
    candidate = load_bundle(artifact)
    incumbent_points = np.array([predict_one(incumbent, x) for x in gate["x"]])
    candidate_points = np.array([predict_one(candidate, x) for x in gate["x"]])
    previous = evaluate(gate["y"], incumbent_points, gate["x"], incumbent["radius_h"], configuration)
    proposed = evaluate(gate["y"], candidate_points, gate["x"], radius, configuration)
    raw, throughput = load_run(Service(store, candidate), gate["rows"], load_cfg)
    timing = statistics([sample["from_schedule_ms"] for sample in raw])
    rules = configuration["update"]
    main, old = proposed["all"], previous["all"]
    checks = {
        "mae": main["mae_h"] <= old["mae_h"] + rules["mae_tolerance_h"],
        "slices": all(m["n"] >= 50 and m["mae_h"] <= previous[key]["mae_h"] + rules["slice_tolerance_h"]
                      for key, m in proposed.items() if key != "all"),
        "underestimate": main["under_mean_all_h"] <= old["under_mean_all_h"] + rules["under_tolerance_h"],
        "coverage": main["coverage"] >= rules["minimum_coverage"],
        "width": main["interval_mean_width_h"] <= rules["maximum_width_h"],
        "service_p95": timing["p95_ms"] <= configuration["release"]["p95_ms"],
        "service_throughput": throughput["successful_rps"] >= load_cfg["requests_per_s"],
        "service_errors": all(r["status"] == 200 for r in raw),
        "compatible_schema": candidate["schema"] == incumbent["schema"] and candidate["features"] == incumbent["features"],
    }
    approved = all(checks.values())
    write_json(output / "reports" / "update_raw.json", raw)
    return {"new_period": fresh["audit"], "gate_period": gate["audit"],
            "new_train": int((~use_cal).sum()), "new_calibration": int(use_cal.sum()),
            "evaluation": {"incumbent": previous, "candidate": proposed},
            "service": {**timing, **throughput}, "checks": checks, "rules": rules,
            "decision": "admit" if approved else "keep_incumbent",
            "candidate": candidate["version"],
            "active_after_update": candidate["version"] if approved else incumbent["version"]}


def experiment(cfg, output, quick):
    out = output / "reports"
    out.mkdir(parents=True, exist_ok=True)
    epoch, data = make_data(cfg, small=quick)
    write_data(data, output / "data")
    files = sorted((output / "data").glob("*.jsonl"))
    code_files = [ROOT / "run.py", ROOT / "config.json", ROOT / "requirements.txt",
                  *sorted((ROOT / "src").glob("*.py"))]
    data_version, code_version = fingerprint(files), fingerprint(code_files)
    write_json(out / "provenance.json", {
        "seed": cfg["seed"], "quick": quick, "epoch_utc": cfg["epoch_utc"],
        "python": platform.python_version(), "platform": platform.platform(),
        "hardware": os.environ.get("ETA_CPU", platform.processor()), "native_threads": 1,
        "versions": {name.split("==")[0]: importlib.metadata.version(name.split("==")[0])
                     for name in (ROOT / "requirements.txt").read_text().splitlines()},
        "sha256_data": {file.name: digest(file) for file in files},
        "sha256_code": {file.relative_to(ROOT).as_posix(): digest(file) for file in code_files},
        "data_version": data_version, "code_version": code_version,
    })
    store = FeatureStore(data["feature_events"])
    periods = cfg["periods"]
    parts = {name: split(data, store, epoch, periods[name], periods[name][1])
             for name in ("train", "select", "calibrate", "test")}
    models, radii, chosen, offline = train_ladder(parts, cfg)
    offline["splits"] = {key: val["audit"] for key, val in parts.items()}
    write_json(out / "offline.json", offline)
    if chosen != "linear":
        raise RuntimeError("The linear-runtime comparison requires the validation-selected linear model")
    paths = {}
    for name, version, fused in (("before", "eta-v1", False), ("after", "eta-v2", True)):
        paths[name] = save_bundle(
            bundle(models[chosen], radii[chosen], version, data_version, code_version, optimize=fused),
            output / "artifacts",
        )
    variants = {name: load_bundle(path) for name, path in paths.items()}
    test = parts["test"]
    expected = predictions(models[chosen], test["x"])
    fast = np.array([predict_one(variants["after"], feature_vector(row, store)) for row in test["rows"]])
    max_delta = float(np.max(np.abs(expected - fast)))
    np.testing.assert_allclose(expected, fast, rtol=0, atol=1e-9)
    services = {name: Service(store, fitted) for name, fitted in variants.items()}
    load_cfg = dict(cfg["load"])
    if quick:
        load_cfg.update(requests_per_repeat=20, repeats=1, warmup=5)
    benchmark = compare(services, test["rows"], load_cfg, paths, out)
    benchmark["parity"] = {"n": len(expected), "max_absolute_difference_h": max_delta,
                           "mae_before_h": float(np.abs(test["y"] - expected).mean()),
                           "mae_after_h": float(np.abs(test["y"] - fast).mean())}
    after = benchmark["variants"]["after"]
    gate = cfg["update"]
    quality = offline["test"][chosen]["all"]
    allowed = (after["from_schedule"]["p95_ms"] <= cfg["release"]["p95_ms"]
               and after["errors"] == 0 and all(r["successful_rps"] >= load_cfg["requests_per_s"]
                                               for r in after["trials"])
               and quality["coverage"] >= gate["minimum_coverage"]
               and quality["interval_mean_width_h"] <= gate["maximum_width_h"])
    benchmark["canary_allowed"] = allowed
    write_json(out / "benchmark.json", benchmark)
    rollout = replay(data, epoch, store, paths, cfg, out, allowed)
    write_json(out / "rollout.json", rollout)
    updated = retrain(data, store, epoch, parts["train"], variants["before"], cfg,
                      (data_version, code_version), output, load_cfg)
    write_json(out / "update.json", updated)
    write_json(output / "active.json", {"version": updated["active_after_update"]})
    render_tables(out)
    print(json.dumps({"selected": chosen, "p95_http_ms": after["from_schedule"]["p95_ms"],
                      "rollout": rollout["state"], "update": updated["decision"]}, indent=2))


def serve(output, port):
    active = json.loads((output / "active.json").read_text())["version"]
    model = load_bundle(output / "artifacts" / active)
    with (output / "data" / "feature_events.jsonl").open(encoding="utf-8") as stream:
        store = FeatureStore(json.loads(line) for line in stream)
    with http_server(Service(store, model), port=port) as server:
        print(f"http://127.0.0.1:{server.server_port}/predict, {active}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "run-output")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if args.serve:
        serve(args.output, args.port)
    else:
        with threadpool_limits(limits=1):
            experiment(json.loads((ROOT / "config.json").read_text()), args.output, args.quick)


if __name__ == "__main__":
    main()
