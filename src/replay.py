"""Exercise shadow, canary, automatic rollback, drift and mature cohorts."""
import csv
from hashlib import sha256
import json
from time import perf_counter

from src.benchmark import statistics
from src.data import DAY
from src.features import FeatureStore
from src.service import Service, load_bundle


def assigned(user, share):
    return int.from_bytes(sha256(user.encode()).digest()[:8], "big") < share * 2**64


class Controller:
    def __init__(self, stable_path, candidate_path, rules):
        self.stable_path = stable_path
        self.stable = load_bundle(stable_path)
        self.candidate = load_bundle(candidate_path)
        self.rules = rules
        self.state = "shadow"
        self.streaks = {"technical_errors": 0, "latency": 0}

    def assess(self, n, errors, p95_ms):
        if n < self.rules["min_requests"]:
            self.streaks = dict.fromkeys(self.streaks, 0)
            return "insufficient_data"
        conditions = {"technical_errors": errors / n > self.rules["error_limit"],
                      "latency": p95_ms > self.rules["p95_ms"]}
        for rule, violated in conditions.items():
            self.streaks[rule] = self.streaks[rule] + 1 if violated else 0
        ready = [name for name, count in self.streaks.items() if count >= self.rules["consecutive"]]
        if ready:
            self.stable = load_bundle(self.stable_path)
            self.state = "rolled_back"
            return "rollback_" + "_and_".join(ready)
        return "hold_violation" if any(conditions.values()) else "within_limits"


def serve_rows(bundle, store, rows):
    responses = []
    service = Service(store, bundle)
    for row in rows:
        body = json.dumps(row).encode()
        start = perf_counter()
        code, encoded = service.encoded(body)
        latency = (perf_counter() - start) * 1000
        result = json.loads(encoded)
        responses.append({"order_id": row["order_id"], "day": row["day"],
                          "request_id": result["request_id"], "version": result["model_version"],
                          "distance_km": row["distance_km"], "status": code, "elapsed_ms": latency,
                          "eta_hours": result["eta_hours"], "degraded": result["degraded"],
                          "reason": result["reason"], "source": result["response_source"]})
    return responses


def day_health(rows):
    errors = sum(r["status"] >= 500 for r in rows)
    return {"n": len(rows), "errors": errors, "error_rate": errors / len(rows) if rows else None,
            "contract_missing": sum(r["reason"] == "feature_contract_missing" for r in rows),
            "degraded": sum(r["degraded"] for r in rows),
            "p95_ms": statistics([r["elapsed_ms"] for r in rows])["p95_ms"] if rows else None}


def matured(served, labels, cutoff_time, snapshot_day):
    lookup = {r["order_id"]: r for r in labels}
    result = []
    for day in sorted({r["day"] for r in served if r["day"] < snapshot_day}):
        group = [r for r in served if r["day"] == day]
        known = [r for r in group if lookup[r["order_id"]]["ready_at"] <= cutoff_time]
        scored = [abs(r["eta_hours"] - lookup[r["order_id"]]["hours"])
                  for r in known if r["eta_hours"] is not None] if len(known) == len(group) else []
        result.append({"snapshot_day": snapshot_day, "forecast_day": day, "n": len(group),
                       "ready_labels": len(known), "label_coverage": len(known) / len(group),
                       "scored": len(scored), "mae_h": sum(scored) / len(scored) if scored else None,
                       "fallback_responses": sum(r["degraded"] for r in group)})
    return result


def replay(data, epoch, store, paths, cfg, out, canary_allowed):
    rules = cfg["release"]
    ctl = Controller(paths["before"], paths["after"], rules)
    start, stop = cfg["periods"]["replay"]
    broken_days = (start + 3, start + 4)
    broken_ids = {r["order_id"] for r in data["orders"] if r["day"] in broken_days}
    bad_events = [{k: v for k, v in r.items() if k != "warehouse_load"}
                  if r["order_id"] in broken_ids else r for r in data["feature_events"]]
    candidate_store = FeatureStore(bad_events)
    log, served, health = [], [], []
    drift = False
    baseline_distance = sum(r["distance_km"] for r in data["orders"] if r["day"] < start) / sum(
        r["day"] < start for r in data["orders"])
    for day in range(start, stop):
        orders = [r for r in data["orders"] if r["day"] == day]
        before = ctl.state
        shadow = ctl.state == "shadow"
        canary = ctl.state == "canary"
        candidate_rows = [r for r in orders if canary and assigned(r["user_id"], rules["canary_share"])]
        stable_rows = [r for r in orders if not canary or not assigned(r["user_id"], rules["canary_share"])]
        stable = serve_rows(ctl.stable, store, stable_rows)
        candidate = serve_rows(ctl.candidate, candidate_store, orders if shadow else candidate_rows)
        served.extend(stable)
        if not shadow:
            served.extend(candidate)
        base_health, test_health = day_health(stable), day_health(candidate)
        decision = "observe_stable"
        if shadow:
            pairs_agree = all(a["status"] == b["status"] == 200 and
                              abs(a["eta_hours"] - b["eta_hours"]) <= 1e-6
                              for a, b in zip(stable, candidate))
            if canary_allowed and pairs_agree and test_health["n"] >= rules["min_requests"]:
                ctl.state = "canary"
                decision = "shadow_checked_start_canary"
            else:
                decision = "hold_shadow"
        elif canary:
            decision = ctl.assess(test_health["n"], test_health["errors"], test_health["p95_ms"])
        elif ctl.state == "rolled_back" and base_health["errors"] == 0 and base_health["p95_ms"] <= rules["p95_ms"]:
            ctl.state = "recovered"
            decision = "verify_stable_after_rollback"

        delta = sum(r["distance_km"] for r in orders) / len(orders) - baseline_distance
        shifted = len(orders) >= 100 and abs(delta) >= rules["distance_shift_km"]
        if shifted and not drift:
            log.append({"event": "distance_mix_shift", "day": day, "n": len(orders),
                        "mean_delta_km": delta, "action": "validate_input_and_wait_for_labels"})
        drift = shifted
        log.append({"event": "window", "day": day, "from": before, "to": ctl.state,
                    "decision": decision, "shadow": shadow, "stable": base_health,
                    "candidate": test_health, "thresholds": rules, "streaks": dict(ctl.streaks),
                    "active_bundle": ctl.stable["version"]})
        health.extend({"day": day, "traffic": traffic, **metrics}
                      for traffic, metrics in (("stable", base_health), ("shadow" if shadow else "canary", test_health)))
    cohorts = []
    for day in (start + 2, start + 18, stop):
        cohorts.extend(matured(served, data["labels"], epoch + day * DAY, day))
    for name, rows in (("incidents.jsonl", log), ("replay_requests.jsonl", served)):
        with (out / name).open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    for name, rows in (("monitor.csv", health), ("maturity.csv", cohorts)):
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return {"state": ctl.state, "incidents": [r for r in log if r["event"] != "window" or r["from"] != r["to"]]}
