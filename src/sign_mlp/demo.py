"""Local image inference for the frozen recommended EP3 model."""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageOps

from sign_mlp.final_evaluation import load_test, read_json, verify_frozen


LOGGER = logging.getLogger(__name__)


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


def gradcam_overlay_data_url(pixels, heatmap):
    """Render an existing normalized map; retain grayscale where response is zero.

    Match the audit: bilinear 7x7 -> 28x28, inferno, alpha=0.7*response.
    The final nearest-neighbor enlargement only makes the 28x28 image legible.
    """
    import tensorflow as tf
    from matplotlib import colormaps

    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.shape != (7, 7) or not np.isfinite(heatmap).all():
        raise ValueError("Grad-CAM no produjo un mapa 7x7 finito.")
    if heatmap.max() <= 0:
        return None
    if heatmap.min() < 0 or heatmap.max() > 1.000001:
        raise ValueError("Grad-CAM no produjo intensidades normalizadas.")
    resized = tf.image.resize(heatmap[..., None], (28, 28), method="bilinear").numpy()[..., 0]
    resized = np.clip(resized, 0, 1)
    gray = np.rint(np.asarray(pixels).reshape(28, 28) * 255).astype(np.uint8)
    background = Image.fromarray(gray).convert("RGBA")
    colors = colormaps["inferno"](resized, bytes=True)
    colors[..., 3] = np.rint(0.7 * resized * 255).astype(np.uint8)
    overlay = Image.alpha_composite(background, Image.fromarray(colors)).convert("RGB")
    overlay = overlay.resize((224, 224), Image.Resampling.NEAREST)
    output = io.BytesIO()
    overlay.save(output, format="PNG")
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
        # Same post-ReLU convolutional output used in protocolo_xai.json.
        self.gradcam_layer = "relu_conv_3" if self.family == "CNN" else None
        self.test_x = self.test_y = None
        self.lock = threading.Lock()

    def _gradcam_response(self, pixels, class_index):
        result = {"gradcam_image": None, "gradcam_target": None,
                  "gradcam_layer": self.gradcam_layer,
                  "gradcam_note": "Grad-CAM está disponible únicamente para la CNN."}
        if self.family != "CNN":
            return result
        result["gradcam_target"] = self.names[class_index]
        try:
            from sign_mlp.evaluate import gradcam_heatmap

            heatmap, _ = gradcam_heatmap(
                self.model, pixels[..., None], class_index=class_index,
                conv_layer_name=self.gradcam_layer,
            )
            result["gradcam_image"] = gradcam_overlay_data_url(pixels, heatmap)
            result["gradcam_note"] = (
                "Intensidad relativa para la clase predicha; no representa confianza ni demuestra causalidad."
                if result["gradcam_image"] else
                "Grad-CAM no produjo una respuesta positiva para esta clase; no se dibuja un mapa."
            )
        except Exception as exc:
            # An unavailable explanation must not replace a valid prediction
            # with a fabricated heatmap or prevent showing its result.
            LOGGER.warning("Grad-CAM no disponible: %s", exc)
            result["gradcam_note"] = "No se pudo generar Grad-CAM para esta predicción; el mapa no está disponible."
        return result

    def predict_pixels(self, pixels):
        """Infer one image and explain the predicted CNN class, including errors."""
        pixels = np.asarray(pixels, dtype=np.float32)
        if pixels.shape != (28, 28) or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
            raise ValueError("La entrada debe tener forma 28x28 y rango 0-1.")
        shape = (1, 28, 28, 1) if self.family == "CNN" else (1, 784)
        with self.lock:
            scores = self.model(pixels.reshape(shape), training=False).numpy()[0]
            ranking = np.argsort(scores)[::-1][:3]
            explanation = self._gradcam_response(pixels, int(ranking[0]))
        return {"model": self.candidate["id"], "predicted": self.names[int(ranking[0])],
                "top3": [{"letter": self.names[int(i)], "score": float(scores[i])} for i in ranking],
                "processed_image": preview_data_url(pixels),
                **explanation,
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
