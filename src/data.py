"""Generate chronological orders, feature events and delayed labels."""
import json
from datetime import datetime

import numpy as np

DAY = 86_400


def make_data(cfg, small=False):
    rng = np.random.default_rng(cfg["seed"])
    epoch = int(datetime.fromisoformat(cfg["epoch_utc"]).timestamp())
    normal, shift, formula = cfg["normal"], cfg["shift"], cfg["target"]
    n = 40 if small else cfg["orders_per_day"]
    orders, events, labels = [], [], []
    for day in range(cfg["periods"]["replay"][1]):
        moved = day >= shift["day"]
        distance = rng.uniform(*(shift if moved else normal)["distance_km"], size=n)
        load = rng.uniform(*normal["warehouse_load"], size=n)
        rain = rng.random(n) < (shift if moved else normal)["rain_probability"]
        noise = rng.normal(0, formula["noise_sd_h"], size=n)
        actual = np.clip(formula["intercept_h"] + formula["km_coefficient"] * distance
                         + formula["load_coefficient"] * load + formula["rain_h"] * rain
                         + noise, *formula["clip_h"])
        for i in range(n):
            key = f"order-{day:03d}-{i:03d}"
            placed = epoch + day * DAY + 3600 + i * 60
            weather = "rain" if rain[i] else "dry"
            orders.append({"order_id": key, "user_id": "user-" + key,
                           "request_id": "req-" + key, "day": day, "event_at": placed - 3,
                           "arrived_at": placed - 1, "decision_at": placed,
                           "distance_km": float(distance[i])})
            events.extend([
                {"order_id": key, "event_at": placed - 900, "arrived_at": placed - 600,
                 "warehouse_load": float(load[i]), "weather": weather},
                {"order_id": key, "event_at": placed - 60, "arrived_at": placed + 120,
                 "warehouse_load": float(1 - load[i]), "weather": weather},
            ])
            delivered = placed + round(float(actual[i]) * 3600)
            arrived = delivered + 1800
            cohort_close = epoch + (day + 1) * DAY + cfg["label_buffer_h"] * 3600
            labels.append({"order_id": key, "hours": float(actual[i]), "hidden_noise": float(noise[i]),
                           "event_at": delivered, "arrived_at": arrived,
                           "ready_at": max(arrived, cohort_close)})
    return epoch, {"orders": orders, "feature_events": events, "labels": labels}


def write_data(data, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
