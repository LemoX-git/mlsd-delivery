"""Versioned ETA service with JSON and a loopback HTTP interface."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np

from src.features import FEATURES, SCHEMA, feature_vector, validate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_bundle(model_bundle, folder):
    directory = folder / model_bundle["version"]
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "bundle.joblib"
    joblib.dump(model_bundle, artifact)
    manifest = {key: model_bundle[key] for key in
                ("version", "schema", "features", "data_version", "code_version", "runtime", "radius_h")}
    manifest.update(sha256=digest(artifact), fallback="high_load_rain_estimate")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return directory


def load_bundle(directory):
    metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    file = directory / "bundle.joblib"
    if digest(file) != metadata["sha256"]:
        raise ValueError("artifact checksum mismatch")
    result = joblib.load(file)
    for field in ("version", "schema", "data_version", "code_version", "runtime", "radius_h"):
        if metadata[field] != result[field]:
            raise ValueError(f"incompatible {field}")
    if result["schema"] != SCHEMA or tuple(metadata["features"]) != FEATURES or result["features"] != FEATURES:
        raise ValueError("incompatible feature schema")
    return result


def predict_one(bundle, values):
    if bundle["runtime"] == "fused_linear":
        value = bundle["bias"] + sum(w * x for w, x in zip(bundle["weights"], values))
    elif isinstance(bundle["model"], (int, float)):
        value = bundle["model"]
    else:
        value = float(bundle["model"].predict(np.array([values], dtype=float))[0])
    return min(168.0, max(1.0, value))


class Service:
    def __init__(self, store, model_bundle):
        self.store = store
        self.bundle = model_bundle

    def handle(self, payload):
        try:
            values = feature_vector(payload, self.store)
        except ValueError as error:
            return 422, self.reply(payload, reason=str(error))
        except (LookupError, TimeoutError) as error:
            conservative = 12 + 0.04 * payload["distance_km"] + 18 + 6
            return 503, self.reply(payload, conservative, degraded=True, reason=str(error),
                                   source="rule")
        estimate = predict_one(self.bundle, values)
        return 200, self.reply(payload, estimate)

    def reply(self, payload, estimate=None, degraded=False, reason=None, source="model"):
        if not isinstance(payload, dict):
            payload = {}
        radius = self.bundle["radius_h"]
        interval = [round(max(1, estimate - radius), 6), round(min(168, estimate + radius), 6)] \
            if estimate is not None and not degraded else None
        return {"request_id": payload.get("request_id"), "model_version": self.bundle["version"],
                "schema_version": self.bundle["schema"], "data_version": self.bundle["data_version"],
                "eta_hours": round(estimate, 6) if estimate is not None else None,
                "interval_hours": interval, "degraded": degraded, "reason": reason,
                "response_source": source if estimate is not None else None}

    def encoded(self, body):
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            status, result = 400, self.reply({}, reason="invalid_json")
        else:
            status, result = self.handle(payload)
        return status, json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")


def http_server(service, port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
                if not 0 <= size <= 8192:
                    raise ValueError
            except ValueError:
                self.send_error(400)
                return
            code, body = service.encoded(self.rfile.read(size))
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
