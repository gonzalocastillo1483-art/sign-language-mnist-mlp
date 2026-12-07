"""Explain fixed EP3 test cases with CNN Grad-CAM and MLP LIME.

These explanations audit already frozen models. They never tune weights,
thresholds or hyperparameters against test. LIME uses 49 fixed 4x4 blocks,
1600 perturbations, black masking, seed 42 and reports local surrogate R².
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from lime.lime_image import LimeImageExplainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sign_mlp.evaluate import gradcam_heatmap
from sign_mlp.final_evaluation import (load_test, predict_batches, read_json, sha256,
                                       verify_frozen, write_json)


def block_segments(image):
    """Identical 49-segment partition for every 28x28 image, no learned masks."""
    if image.shape[:2] != (28, 28):
        raise ValueError("LIME requiere imagen 28x28.")
    return np.repeat(np.repeat(np.arange(49).reshape(7, 7), 4, axis=0), 4, axis=1)


def select_cases(y, cnn_pred, class_metrics):
    """First acierto/error in each of the three weakest CNN true classes."""
    weak = class_metrics[class_metrics.model == "CNN"].sort_values(["f1", "letter"]).head(3)
    cases = []
    for row in weak.itertuples():
        for correct in (True, False):
            indices = np.flatnonzero((y == row.class_index) & ((cnn_pred == y) == correct))
            if len(indices):
                cases.append({"test_index": int(indices[0]), "reason": f"{'acierto' if correct else 'error'} CNN, clase débil {row.letter}"})
    return cases


def audit_xai(root, samples=1600):
    root = Path(root).resolve()
    folder, images = root / "reports/ep3", root / "images/ep3"
    selection, protocol, _ = verify_frozen(root)
    evaluation = read_json(folder / "evaluacion_final.json")
    if sha256(folder / "predicciones_finales.npz") != evaluation["predictions_sha256"]:
        raise ValueError("Predicciones de evaluación alteradas.")
    x, y = load_test(root, protocol["class_labels"])
    names = protocol["class_names"]
    with np.load(folder / "predicciones_finales.npz", allow_pickle=False) as cache:
        cnn_prob, mlp_prob = cache["prob_CNN"], cache["prob_MLP"]
    cases = select_cases(y, cnn_prob.argmax(axis=1), pd.read_csv(folder / "metricas_por_clase.csv"))
    models = {family: tf.keras.models.load_model(root / item["path"], compile=False)
              for family, item in selection["models"].items()}
    maps, records = {}, []
    fig, axes = plt.subplots(len(cases), 4, figsize=(11, 2.5 * len(cases)), squeeze=False)
    for row, case in enumerate(cases):
        idx = case["test_index"]
        image = x[idx].reshape(28, 28)
        truth, cnn_target, mlp_target = int(y[idx]), int(cnn_prob[idx].argmax()), int(mlp_prob[idx].argmax())
        cnn_map, _ = gradcam_heatmap(models["CNN"], image[..., None], cnn_target, "relu_conv_3")
        cnn_true_map, _ = gradcam_heatmap(models["CNN"], image[..., None], truth, "relu_conv_3")
        before = models["MLP"](x[idx:idx+1], training=False).numpy()
        explainer = LimeImageExplainer(random_state=42, kernel_width=0.25, feature_selection="none")
        explanation = explainer.explain_instance(
            np.repeat(image[..., None], 3, axis=-1),
            classifier_fn=lambda batch: predict_batches(models["MLP"], batch.mean(axis=-1).reshape(-1, 784)),
            labels=(mlp_target,), top_labels=None, hide_color=0,
            segmentation_fn=block_segments, num_features=49, num_samples=samples,
            batch_size=128, random_seed=42,
        )
        after = models["MLP"](x[idx:idx+1], training=False).numpy()
        np.testing.assert_array_equal(before, after)
        segment_weights = np.zeros(49)
        for segment, coefficient in explanation.local_exp[mlp_target]:
            segment_weights[segment] = coefficient
        lime_map = segment_weights[block_segments(image)]
        record = {
            **case, "real": names[truth], "cnn_predicted": names[cnn_target],
            "cnn_score": float(cnn_prob[idx, cnn_target]), "mlp_predicted": names[mlp_target],
            "mlp_score": float(mlp_prob[idx, mlp_target]), "lime_target": names[mlp_target],
            "lime_surrogate_r2": float(explanation.score),
            "lime_local_prediction": float(np.asarray(explanation.local_pred).reshape(-1)[0]),
            "lime_network_prediction": float(mlp_prob[idx, mlp_target]),
            "gradcam_positive_max": float(cnn_map.max()),
            "gradcam_true_positive_max": float(cnn_true_map.max()),
        }
        if not all(np.isfinite(v).all() for v in (cnn_map, cnn_true_map, lime_map)):
            raise ValueError("XAI produjo valores no finitos.")
        records.append(record)
        maps[f"cnn_pred_{idx}"] = cnn_map
        maps[f"cnn_true_{idx}"] = cnn_true_map
        maps[f"mlp_lime_{idx}"] = lime_map
        axes[row, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"Test #{idx} · real {names[truth]}")
        for col, heat, label in ((1, cnn_map, f"CNN predice {names[cnn_target]} ({cnn_prob[idx, cnn_target]:.1%})"),
                                  (2, cnn_true_map, f"CNN: objetivo real {names[truth]}")):
            resized = tf.image.resize(heat[..., None], (28, 28)).numpy().squeeze()
            axes[row, col].imshow(image, cmap="gray", vmin=0, vmax=1)
            axes[row, col].imshow(resized, cmap="inferno", vmin=0, vmax=1, alpha=0.7 * resized)
            axes[row, col].set_title(label)
        lim = max(abs(lime_map).max(), 1e-8)
        axes[row, 3].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row, 3].imshow(lime_map, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.72)
        axes[row, 3].set_title(f"MLP: LIME de {names[mlp_target]}\nR² local {explanation.score:.3f}")
        for ax in axes[row]:
            ax.axis("off")
        # A readable individual artifact for notebook/slides.
        single, sx = plt.subplots(1, 3, figsize=(9, 3))
        sx[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        sx[0].set_title(f"Test #{idx} · real {names[truth]}")
        sx[1].imshow(image, cmap="gray", vmin=0, vmax=1)
        up = tf.image.resize(cnn_map[..., None], (28, 28)).numpy().squeeze()
        sx[1].imshow(up, cmap="inferno", vmin=0, vmax=1, alpha=0.7 * up)
        sx[1].set_title(f"Grad-CAM: CNN {names[cnn_target]}")
        sx[2].imshow(lime_map, cmap="RdBu_r", vmin=-lim, vmax=lim)
        sx[2].set_title(f"LIME: MLP {names[mlp_target]}\nR² {explanation.score:.3f}")
        for ax in sx:
            ax.axis("off")
        single.tight_layout()
        single.savefig(images / f"xai_test_{idx}.png", dpi=180)
        plt.close(single)
        print(record, flush=True)
    fig.suptitle("Mismas imágenes para ambas redes: Grad-CAM (CNN) y LIME (MLP)\nGrad-CAM 7x7 ampliado, escala por mapa. LIME: rojo favorece, azul reduce el score objetivo.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(images / "auditoria_xai.png", dpi=180)
    plt.close(fig)
    np.savez_compressed(folder / "mapas_xai.npz", **maps)
    pd.DataFrame(records).to_csv(folder / "casos_xai.csv", index=False)
    write_json(folder / "protocolo_xai.json", {
        "checkpoint_hashes": {f: item["sha256"] for f, item in selection["models"].items()},
        "gradcam": {"layer": "relu_conv_3", "target": "logit de la clase predicha y de la real", "native_resolution": [7, 7]},
        "lime": {"version": "0.2.0.1", "seed": 42, "samples": samples, "segments": 49,
                 "block_pixels": [4, 4], "hide_color": 0, "kernel_width": 0.25,
                 "target": "softmax de la clase predicha de MLP", "local_fidelity": "R² del sustituto ponderado"},
        "selection": "Primer acierto y primer error de las tres clases de menor F1 CNN; mismas imágenes para MLP.",
        "cases": records,
        "limits": "No son pruebas causales ni de confianza o equidad. LIME depende de la segmentación y del negro usado para ocultar bloques. Su fidelidad puede ser baja; Grad-CAM es grueso y puede ser nulo para una clase.",
        "code_sha256": sha256(__file__),
    })
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--samples", type=int, default=1600)
    args = parser.parse_args()
    audit_xai(args.project_root, args.samples)
