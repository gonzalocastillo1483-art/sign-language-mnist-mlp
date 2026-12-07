"""Meaningful checks for class mapping, checkpoint integrity and demo inference."""
import base64
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from sign_mlp.demo import DemoPredictor, image_to_pixels
from sign_mlp.final_evaluation import (load_test, metric_summary, read_json,
                                       sha256, validate_probabilities, verify_frozen,
                                       canonical_json_sha256)


class EvaluationTests(unittest.TestCase):
    def test_selection_hash_is_portable_but_detects_content_changes(self):
        windows = json.loads('{\r\n  "id": "CNN-2",\r\n  "seed": 42\r\n}')
        linux = json.loads('{"seed":42,"id":"CNN-2"}')
        self.assertEqual(canonical_json_sha256(windows), canonical_json_sha256(linux))
        linux["id"] = "CNN-0"
        self.assertNotEqual(canonical_json_sha256(windows), canonical_json_sha256(linux))

    def test_integrity_rejects_altered_checkpoint(self):
        selection, protocol, _ = verify_frozen(ROOT)
        audit = read_json(ROOT / "reports/ep3/auditoria_datos.json")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "reports/ep3").mkdir(parents=True)
            for item in selection["models"].values():
                target = root / item["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"altered checkpoint")
            for name, value in (("seleccion_modelos.json", selection), ("reproducibilidad.json", protocol), ("auditoria_datos.json", audit)):
                (root / "reports/ep3" / name).write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Huella del modelo"):
                verify_frozen(root)

    def test_j_gap_does_not_shift_output_letters(self):
        _, protocol, _ = verify_frozen(ROOT)
        x, y = load_test(ROOT, protocol["class_labels"])
        self.assertEqual(protocol["class_names"][9], "K")
        self.assertEqual(protocol["class_names"][23], "Y")
        self.assertEqual(x.shape, (7172, 784))
        self.assertEqual(len(set(y)), 24)

    def test_metrics_reconcile_independent_confusion_counts(self):
        with np.load(ROOT / "reports/ep3/predicciones_finales.npz", allow_pickle=False) as cache:
            truth = cache["y_test"]
            for family in ("MLP", "CNN"):
                probability = cache[f"prob_{family}"]
                pred = probability.argmax(axis=1)
                counts = np.zeros((24, 24), dtype=int)
                np.add.at(counts, (truth, pred), 1)
                tp = counts.diagonal()
                precision = np.divide(tp, counts.sum(0), out=np.zeros(24), where=counts.sum(0) != 0)
                recall = tp / counts.sum(1)
                f1 = np.divide(2 * precision * recall, precision + recall,
                               out=np.zeros(24), where=(precision + recall) != 0)
                summary = metric_summary(truth, probability)
                self.assertEqual(counts.sum(), 7172)
                self.assertEqual(summary["correct"], int(tp.sum()))
                self.assertAlmostEqual(summary["f1_macro"], f1.mean(), places=12)
                self.assertAlmostEqual(summary["accuracy"], tp.sum() / counts.sum(), places=12)

    def test_invalid_probabilities_fail_instead_of_producing_metrics(self):
        with self.assertRaises(ValueError):
            validate_probabilities(np.ones((2, 24)), 2, 24)
        with self.assertRaises(ValueError):
            validate_probabilities(np.full((2, 24), np.nan), 2, 24)


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = DemoPredictor(ROOT)

    def test_png_roundtrip_matches_frozen_prediction_and_normalizes_once(self):
        x, y = load_test(ROOT, [ord(n) - 65 for n in self.predictor.names])
        image = Image.fromarray(np.rint(x[168].reshape(28, 28) * 255).astype(np.uint8))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        pixels = image_to_pixels(buffer.getvalue())
        np.testing.assert_allclose(pixels, x[168].reshape(28, 28), atol=1e-7)
        result = self.predictor.predict_pixels(pixels)
        with np.load(ROOT / "reports/ep3/predicciones_finales.npz", allow_pickle=False) as cache:
            expected = cache["prob_CNN"][168]
        self.assertEqual(result["predicted"], "H")
        self.assertEqual(self.predictor.names[int(y[168])], "G")
        self.assertAlmostEqual(result["top3"][0]["score"], float(expected.max()), places=5)

    def test_rgb_image_is_resized_and_invalid_pixels_rejected(self):
        buffer = io.BytesIO()
        Image.new("RGB", (90, 50), (255, 255, 255)).save(buffer, format="PNG")
        pixels = image_to_pixels(buffer.getvalue())
        self.assertEqual(pixels.shape, (28, 28))
        self.assertTrue(np.all(pixels == 1))
        with self.assertRaises(ValueError):
            self.predictor.predict_pixels(np.ones((784,)))
        with self.assertRaises(ValueError):
            self.predictor.predict_test(-1)

    def test_http_upload_and_invalid_image(self):
        from http.server import ThreadingHTTPServer
        from scripts.demo_ep3 import make_handler
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.predictor))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url + "/api/example?index=0") as response:
                example = json.load(response)
            request = Request(url + "/api/predict", data=json.dumps({"image": example["processed_image"]}).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request) as response:
                uploaded = json.load(response)
            self.assertEqual(example["predicted"], uploaded["predicted"])
            bad = Request(url + "/api/predict", data=b'{"image":"not an image"}', headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as error:
                urlopen(bad)
            self.assertEqual(error.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
