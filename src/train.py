"""Chronological model selection, interval calibration and offline evaluation."""
import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import DAY
from src.features import FEATURES, SCHEMA, feature_vector


def split(data, store, epoch, days, cutoff):
    labels = {row["order_id"]: row for row in data["labels"]}
    rows = [r for r in data["orders"] if days[0] <= r["day"] < days[1]]
    ready = [r for r in rows if labels[r["order_id"]]["ready_at"] <= epoch + cutoff * DAY]
    return {"rows": ready,
            "x": np.array([feature_vector(r, store) for r in ready]),
            "y": np.array([labels[r["order_id"]]["hours"] for r in ready]),
            "day": np.array([r["day"] for r in ready]),
            "audit": {"start_day": days[0], "end_day_exclusive": days[1],
                      "label_cutoff_day": cutoff, "total": len(rows),
                      "ready": len(ready), "excluded_immature": len(rows) - len(ready)}}


def train_model(kind, train):
    if kind == "median":
        return float(np.median(train["y"]))
    if kind == "linear":
        model = make_pipeline(StandardScaler(), LinearRegression())
    else:
        model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15,
                                              random_state=2026, early_stopping=False)
    return model.fit(train["x"], train["y"])


def predictions(model, x):
    if isinstance(model, (float, int)):
        return np.full(len(x), model)
    return np.clip(model.predict(x), 1, 168)


def conformal(y, pred, level):
    errors = np.sort(np.abs(y - pred))
    rank = min(len(errors), math.ceil((len(errors) + 1) * level))
    return float(errors[rank - 1])


def masks(x, cfg):
    return {"all": np.ones(len(x), dtype=bool),
            "long_routes": x[:, 0] >= cfg["slices"]["long_km"],
            "rain": x[:, 2] == 1,
            "high_load": x[:, 1] >= cfg["slices"]["high_load"]}


def evaluate(truth, pred, features, radius, cfg):
    result = {}
    for name, mask in masks(features, cfg).items():
        y, p = truth[mask], pred[mask]
        if not len(y):
            result[name] = {"n": 0}
            continue
        lo, hi = np.maximum(1, p - radius), np.minimum(168, p + radius)
        residual = y - p
        shortfall = residual[residual > 0]
        result[name] = {
            "n": len(y), "mae_h": float(np.abs(residual).mean()),
            "under_n": len(shortfall), "under_rate": float((residual > 0).mean()),
            "under_mean_all_h": float(np.maximum(0, residual).mean()),
            "under_mean_when_under_h": float(shortfall.mean()) if len(shortfall) else 0.0,
            "coverage": float(((lo <= y) & (y <= hi)).mean()),
            "interval_mean_width_h": float((hi - lo).mean()),
        }
    return result


def interval_difference(y, baseline, model, days, cfg):
    delta = np.abs(y - baseline) - np.abs(y - model)
    blocks = np.unique(days)
    totals = np.array([delta[days == day].sum() for day in blocks])
    counts = np.array([(days == day).sum() for day in blocks])
    rng = np.random.default_rng(cfg["seed"] + 1)
    indices = rng.integers(len(blocks), size=(cfg["bootstrap_repeats"], len(blocks)))
    draws = totals[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {"estimate_h": float(delta.mean()), "lo_h": float(np.quantile(draws, .025)),
            "hi_h": float(np.quantile(draws, .975)), "blocks": len(blocks),
            "replicates": cfg["bootstrap_repeats"], "unit": "UTC prediction day"}


def train_ladder(parts, cfg):
    kinds = ("median", "linear", "boosted")
    models = {kind: train_model(kind, parts["train"]) for kind in kinds}
    val = parts["select"]
    validation = {kind: float(np.abs(val["y"] - predictions(model, val["x"])).mean())
                  for kind, model in models.items()}
    selected = "median"
    for kind in kinds[1:]:
        if validation[selected] - validation[kind] >= cfg["selection_margin_h"]:
            selected = kind
    cal, test = parts["calibrate"], parts["test"]
    radii = {kind: conformal(cal["y"], predictions(model, cal["x"]), cfg["interval_level"])
             for kind, model in models.items()}
    test_pred = {kind: predictions(model, test["x"]) for kind, model in models.items()}
    return models, radii, selected, {
        "validation_mae_h": validation, "selected": selected, "interval_radii_h": radii,
        "test": {kind: evaluate(test["y"], pred, test["x"], radii[kind], cfg)
                 for kind, pred in test_pred.items()},
        "paired_mae_improvement_vs_median": interval_difference(
            test["y"], test_pred["median"], test_pred[selected], test["day"], cfg),
    }


def bundle(model, radius, version, data_version, code_version, optimize=False):
    out = {"version": version, "schema": SCHEMA, "features": FEATURES,
           "data_version": data_version, "code_version": code_version,
           "radius_h": radius, "runtime": "sklearn", "model": model}
    if optimize:
        scale, linear = model.steps[0][1], model.steps[1][1]
        weights = linear.coef_ / scale.scale_
        out.update(runtime="fused_linear", model=None, weights=tuple(float(x) for x in weights),
                   bias=float(linear.intercept_ - np.dot(weights, scale.mean_)))
    return out
