"""Run the local EP3 prototype, or predict one image from the command line.

python scripts/demo_ep3.py                    # http://127.0.0.1:8765
python scripts/demo_ep3.py --test-index 0     # JSON result
python scripts/demo_ep3.py --image mano.png   # grayscale/resize and predict
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sign_mlp.demo import DemoPredictor, image_to_pixels


def make_handler(predictor):
    """Create the small local-only HTTP interface around the same inference API."""
    class Handler(BaseHTTPRequestHandler):
        def json_response(self, payload, status=200):
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                raw = (predictor.root / "demo/index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif url.path == "/api/example":
                try:
                    index = int(parse_qs(url.query).get("index", ["0"])[0])
                    self.json_response(predictor.predict_test(index))
                except (ValueError, IndexError) as exc:
                    self.json_response({"error": str(exc)}, 400)
            elif url.path == "/api/cases":
                cases = json.loads((predictor.root / "reports/ep3/casos_demo.json").read_text(encoding="utf-8"))
                self.json_response(cases)
            else:
                self.json_response({"error": "Ruta no encontrada"}, 404)

        def do_POST(self):
            if self.path != "/api/predict":
                self.json_response({"error": "Ruta no encontrada"}, 404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8_000_000:
                    raise ValueError("Selecciona una imagen de hasta 5 MB.")
                payload = json.loads(self.rfile.read(size))
                encoded = payload["image"].split(",", 1)[-1]
                data = base64.b64decode(encoded, validate=True)
                self.json_response(predictor.predict_pixels(image_to_pixels(data)))
            except (ValueError, KeyError, OSError, TypeError) as exc:
                self.json_response({"error": "No se pudo procesar la imagen: " + str(exc)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-index", type=int)
    mode.add_argument("--image", type=Path)
    args = parser.parse_args()
    predictor = DemoPredictor(args.project_root)
    if args.test_index is not None or args.image:
        result = predictor.predict_file(args.image) if args.image else predictor.predict_test(args.test_index)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(predictor))
    print(f"Demo lista en http://127.0.0.1:{args.port} (Ctrl+C para cerrar)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
