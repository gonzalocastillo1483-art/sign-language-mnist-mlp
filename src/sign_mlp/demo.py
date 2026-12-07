"""Local image inference for the frozen recommended EP3 model."""
from __future__ import annotations

import base64
import io
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageOps

from sign_mlp.final_evaluation import load_test, read_json, verify_frozen


def image_to_pixels(data):
    """Apply EXIF orientation, grayscale, bilinear 28x28 resize and /255 once.

    The prototype does not detect/crop hands or correct the background. The
    processed preview makes those limits visible before interpreting a result.
    """
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Usa una imagen de hasta 20 megapíxeles.")
        image = ImageOps.exif_transpose(source).convert("L")
        if image.size != (28, 28):
            image = image.resize((28, 28), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels


def preview_data_url(pixels):
    image = Image.fromarray(np.rint(np.asarray(pixels).reshape(28, 28) * 255).astype(np.uint8))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


class DemoPredictor:
    """Load a verified checkpoint once; support files and indexed test examples."""
    def __init__(self, project_root):
        from tensorflow import keras
        self.root = Path(project_root).resolve()
        selection, protocol, _ = verify_frozen(self.root)
        recommendation = read_json(self.root / "reports/ep3/modelo_recomendado.json")
        self.family = recommendation["family"]
        self.candidate = selection["models"][self.family]
        if recommendation["sha256"] != self.candidate["sha256"]:
            raise ValueError("La recomendación no corresponde al modelo congelado.")
        self.names = protocol["class_names"]
        self.model = keras.models.load_model(self.root / self.candidate["path"], compile=False)
        self.test_x = self.test_y = None
        self.lock = threading.Lock()

    def predict_pixels(self, pixels):
        """Infer one normalized 28x28 image, returning a ranked top three."""
        pixels = np.asarray(pixels, dtype=np.float32)
        if pixels.shape != (28, 28) or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
            raise ValueError("La entrada debe tener forma 28x28 y rango 0-1.")
        shape = (1, 28, 28, 1) if self.family == "CNN" else (1, 784)
        with self.lock:
            scores = self.model(pixels.reshape(shape), training=False).numpy()[0]
        ranking = np.argsort(scores)[::-1][:3]
        return {"model": self.candidate["id"], "predicted": self.names[int(ranking[0])],
                "top3": [{"letter": self.names[int(i)], "score": float(scores[i])} for i in ranking],
                "processed_image": preview_data_url(pixels),
                "scope": "24 letras estáticas ASL. J y Z excluidas. El score softmax no garantiza que la predicción sea correcta."}

    def predict_file(self, path):
        return self.predict_pixels(image_to_pixels(Path(path).read_bytes()))

    def predict_test(self, index):
        if self.test_x is None:
            self.test_x, self.test_y = load_test(self.root, [ord(n) - 65 for n in self.names])
        index = int(index)
        if not 0 <= index < len(self.test_y):
            raise ValueError("El índice debe estar entre 0 y 7171.")
        result = self.predict_pixels(self.test_x[index].reshape(28, 28))
        result.update(test_index=index, actual=self.names[int(self.test_y[index])])
        result["correct"] = result["predicted"] == result["actual"]
        return result
