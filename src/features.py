"""The same point-in-time feature path is used for training and serving."""
from collections import defaultdict

FEATURES = ("distance_km", "warehouse_load", "rain")
SCHEMA = "delivery-input-v1"


class FeatureStore:
    def __init__(self, events):
        self.events = defaultdict(list)
        for event in events:
            self.events[event["order_id"]].append(event)
        self.unavailable = False

    def get(self, order_id, decision_at):
        if self.unavailable:
            raise TimeoutError("feature_timeout")
        visible = (e for e in self.events.get(order_id, ())
                   if e["event_at"] <= decision_at and e["arrived_at"] <= decision_at)
        result = max(visible, key=lambda e: (e["event_at"], e["arrived_at"]), default=None)
        if result is None:
            raise LookupError("features_missing")
        return result


def bounded(value, high):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and 0 <= value <= high


def validate(payload):
    if not isinstance(payload, dict):
        raise ValueError("invalid_request")
    for field in ("order_id", "request_id"):
        if not isinstance(payload.get(field), str) or not payload[field]:
            raise ValueError("missing_" + field)
    if type(payload.get("decision_at")) is not int or payload["decision_at"] < 0:
        raise ValueError("invalid_decision_at")
    if not bounded(payload.get("distance_km"), 1000):
        raise ValueError("invalid_distance_km")
    for field in ("event_at", "arrived_at"):
        if field in payload and (type(payload[field]) is not int or payload[field] > payload["decision_at"]):
            raise ValueError("order_not_visible")


def feature_vector(payload, store):
    validate(payload)
    record = store.get(payload["order_id"], payload["decision_at"])
    if "weather" not in record or "warehouse_load" not in record:
        raise LookupError("feature_contract_missing")
    if record["weather"] not in ("dry", "rain"):
        raise ValueError("unknown_weather")
    if not bounded(record["warehouse_load"], 1):
        raise ValueError("invalid_warehouse_load")
    return (float(payload["distance_km"]), float(record["warehouse_load"]),
            float(record["weather"] == "rain"))
