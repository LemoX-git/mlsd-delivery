import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.benchmark import load_run
from src.data import DAY, make_data
from src.features import FeatureStore, feature_vector
from src.replay import Controller, assigned
from src.service import Service, load_bundle, save_bundle
from src.train import bundle, conformal, split, train_model


CFG = json.loads(Path("config.json").read_text())
PAYLOAD = {"order_id": "o", "request_id": "r", "decision_at": 100, "distance_km": 100}
EVENT = {"order_id": "o", "event_at": 90, "arrived_at": 95, "warehouse_load": 0.5, "weather": "dry"}


class ProjectTests(unittest.TestCase):
    def test_late_and_future_events_do_not_change_prediction(self):
        svc = Service(FeatureStore([EVENT]), bundle(25.0, 5, "a", "d", "c"))
        before = feature_vector(PAYLOAD, svc.store)
        svc.store.events["o"].extend([
            {**EVENT, "event_at": 99, "arrived_at": 101, "warehouse_load": 1.0},
            {**EVENT, "event_at": 101, "warehouse_load": 0.0},
        ])
        self.assertEqual(feature_vector(PAYLOAD, svc.store), before)
        self.assertEqual(before, (100, 0.5, 0))
        self.assertEqual(feature_vector({**PAYLOAD, "decision_at": 101}, svc.store)[1], 0)

    def test_service_schema_timeout_and_json_field_order(self):
        store = FeatureStore([EVENT])
        svc = Service(store, bundle(25.0, 5, "v", "d", "c"))
        first = svc.encoded(json.dumps(PAYLOAD))
        self.assertEqual(first, svc.encoded(json.dumps(dict(reversed(list(PAYLOAD.items()))))))
        self.assertEqual(svc.handle({"order_id": "o"})[0], 422)
        event = store.events["o"][0].copy()
        store.events["o"][0] = {**event, "weather": "unknown"}
        self.assertEqual(svc.handle(PAYLOAD)[1]["reason"], "unknown_weather")
        store.events["o"][0] = {k: v for k, v in event.items() if k != "warehouse_load"}
        self.assertEqual(svc.handle(PAYLOAD)[1]["reason"], "feature_contract_missing")
        store.unavailable = True
        code, result = svc.handle(PAYLOAD)
        self.assertEqual((code, result["reason"], result["response_source"]), (503, "feature_timeout", "rule"))
        self.assertTrue(result["degraded"])
        self.assertIsNone(result["interval_hours"])

    def test_fused_linear_parity_in_service(self):
        rng = np.random.default_rng(7)
        x = rng.random((80, 3))
        model = train_model("linear", {"x": x, "y": 12 + x @ [0.04, 18, 6]})
        store = FeatureStore([EVENT])
        a = Service(store, bundle(model, 5, "a", "d", "c"))
        b = Service(store, bundle(model, 5, "b", "d", "c", optimize=True))
        for field in ("eta_hours", "interval_hours"):
            self.assertEqual(a.handle(PAYLOAD)[1][field], b.handle(PAYLOAD)[1][field])

    def test_maturity_and_exact_boundary(self):
        epoch, data = make_data(CFG, small=True)
        store = FeatureStore(data["feature_events"])
        assert data["labels"][0]["ready_at"] == epoch + 8 * DAY + 3600
        early = split(data, store, epoch, (0, 2), 8)
        later = split(data, store, epoch, (0, 2), 9)
        self.assertEqual(early["audit"]["ready"], 0)
        self.assertEqual(later["audit"]["ready"], 40)
        self.assertEqual(later["x"].shape, (40, 3))
        self.assertEqual(conformal(np.array([1, 2, 3]), np.zeros(3), .9), 3)

    def test_rollback_restores_manifest_and_handles_small_window(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = save_bundle(bundle(25.0, 5, "v1", "old", "c1"), root)
            new = save_bundle(bundle(25.0, 4, "v2", "new", "c2"), root)
            self.assertEqual(load_bundle(new)["radius_h"], 4)
            ctl = Controller(old, new, CFG["release"])
            ctl.state = "canary"
            self.assertEqual(ctl.assess(25, 2, 20), "hold_violation")
            self.assertEqual(ctl.assess(3, 3, 200), "insufficient_data")
            self.assertEqual(ctl.state, "canary")
            self.assertEqual(ctl.assess(25, 0, 101), "hold_violation")
            self.assertEqual(ctl.assess(25, 0, 101), "rollback_latency")
            self.assertEqual(ctl.stable["version"], "v1")
            self.assertEqual(ctl.stable["data_version"], "old")
            self.assertEqual(ctl.stable["radius_h"], 5)
            self.assertEqual(ctl.stable["code_version"], "c1")
            manifest_path = new / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["features"].reverse()
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_bundle(new)

    def test_sticky_membership(self):
        cohort = [f"u-{i}" for i in range(100)]
        small = {u for u in cohort if assigned(u, .05)}
        large = {u for u in cohort if assigned(u, .2)}
        self.assertTrue(small <= large)
        self.assertEqual(large, {u for u in reversed(cohort) if assigned(u, .2)})

    def test_http_load_uses_real_encoding_and_response(self):
        service = Service(FeatureStore([EVENT]), bundle(25.0, 5, "a", "d", "c"))
        measurements, counts = load_run(service, [PAYLOAD, PAYLOAD], {
            "requests_per_s": 20, "requests_per_repeat": 2, "warmup": 1,
        })
        self.assertEqual([m["status"] for m in measurements], [200, 200])
        self.assertGreater(counts["successful_rps"], 0)


if __name__ == "__main__":
    unittest.main()
