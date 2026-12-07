"""Evaluate frozen EP3 checkpoints, with integrity checks and reusable predictions.

No training or hyperparameter selection takes place in this module. A second
execution reuses the verified predictions of the same checkpoints and CSVs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             log_loss, precision_recall_fscore_support, roc_auc_score)

from sign_mlp.data import stratified_train_validation_split


def sha256(path):
    """Hash a file without loading all its bytes into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Replace a JSON atomically after serializing all its contents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_json_sha256(value):
    """Hash JSON contents independently of CRLF/LF, indentation and key order."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_frozen(project_root):
    """Reject incomplete selection, altered checkpoints, classes or input files."""
    root = Path(project_root)
    folder = root / "reports/ep3"
    selection = read_json(folder / "seleccion_modelos.json")
    protocol = read_json(folder / "reproducibilidad.json")
    audit = read_json(folder / "auditoria_datos.json")
    if (selection.get("status") != "complete" or not selection.get("frozen_before_test")
            or selection.get("configurations_completed") != 9 or selection.get("test_opened") is not False):
        raise ValueError("La selección original no está completa y congelada antes de test.")
    expected_labels = list(range(9)) + list(range(10, 25))
    expected_names = [chr(65 + label) for label in expected_labels]
    if (protocol["class_labels"] != expected_labels or protocol["class_names"] != expected_names
            or selection["protocol_fingerprint"] != protocol["protocol_fingerprint"]):
        raise ValueError("Orden de clases o protocolo inconsistente.")
    hashes = {}
    for family in ("MLP", "CNN"):
        item = selection["models"][family]
        if item["class_labels"] != expected_labels or item["class_names"] != expected_names:
            raise ValueError("El modelo usa un orden de clases diferente.")
        model_hash = sha256(root / item["path"])
        if model_hash != item["sha256"] or model_hash != protocol["selected_model_sha256"][family]:
            raise ValueError(f"Huella del modelo {family} distinta de la selección congelada.")
        hashes[item["path"]] = model_hash
    for name, key in (("train", "sha256_train"), ("test", "sha256_test")):
        path = f"data/raw/sign_mnist_{name}.csv"
        hashes[path] = sha256(root / path)
        if hashes[path] != audit["trazabilidad"][key]:
            raise ValueError(f"El CSV {name} no coincide con la auditoría de datos.")
    if hashes["data/raw/sign_mnist_train.csv"] != protocol["train_csv_sha256"]:
        raise ValueError("El entrenamiento utilizó otra copia de los datos.")
    hashes["reports/ep3/seleccion_modelos.json"] = canonical_json_sha256(selection)
    return selection, protocol, hashes


def validate_probabilities(probabilities, n_rows, n_classes):
    """Require finite class probabilities and the documented output dimensions."""
    values = np.asarray(probabilities)
    if values.shape != (n_rows, n_classes) or not np.isfinite(values).all():
        raise ValueError("Dimensiones o probabilidades no válidas.")
    if values.min() < 0 or values.max() > 1 or not np.allclose(values.sum(axis=1), 1, atol=1e-5):
        raise ValueError("La salida no es una distribución softmax.")
    return values


def load_test(root, labels):
    """Normalize the official CSV and map labels using the frozen class order."""
    frame = pd.read_csv(Path(root) / "data/raw/sign_mnist_test.csv")
    expected_columns = ["label"] + [f"pixel{i}" for i in range(1, 785)]
    if list(frame.columns) != expected_columns or frame.isna().any().any():
        raise ValueError("Esquema de test inválido.")
    pixels = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
        raise ValueError("Píxeles de test fuera del rango 0-255.")
    mapping = {label: i for i, label in enumerate(labels)}
    if set(frame["label"].unique()) != set(labels):
        raise ValueError("Las clases del test no coinciden con el manifiesto.")
    y = np.asarray([mapping[int(label)] for label in frame["label"]], dtype=np.int64)
    return pixels / 255.0, y


def predict_batches(model, images, batch_size=128):
    """Infer in fixed batches with Dropout/augmentation off and BN in inference."""
    return np.concatenate([
        model(images[start:start + batch_size], training=False).numpy()
        for start in range(0, len(images), batch_size)
    ])


def metric_summary(y, probabilities):
    """Return global metrics and a descriptive 10-bin confidence audit."""
    probabilities = validate_probabilities(probabilities, len(y), 24)
    pred = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=np.arange(24), average="macro", zero_division=0,
    )
    confidence = probabilities.max(axis=1)
    correct = pred == y
    bins = []
    for index in range(10):
        mask = (confidence >= index / 10) & ((confidence < (index + 1) / 10) if index < 9 else (confidence <= 1))
        count = int(mask.sum())
        bins.append({"bin": index, "n": count,
                     "accuracy": float(correct[mask].mean()) if count else None,
                     "mean_score": float(confidence[mask].mean()) if count else None})
    ece = sum(b["n"] / len(y) * abs(b["accuracy"] - b["mean_score"]) for b in bins if b["n"])
    return {
        "test_images": len(y), "correct": int(correct.sum()), "errors": int((~correct).sum()),
        "accuracy": float(accuracy_score(y, pred)), "precision_macro": float(precision),
        "recall_macro": float(recall), "f1_macro": float(f1),
        "crossentropy": float(log_loss(y, probabilities, labels=np.arange(24))),
        "roc_auc_ovr_macro": float(roc_auc_score(y, probabilities, labels=np.arange(24),
                                                multi_class="ovr", average="macro")),
        "ece_10_bins": float(ece), "confidence_bins": bins,
        "errors_score_ge_0_9": int(((~correct) & (confidence >= 0.9)).sum()),
    }


def evaluate_frozen(project_root):
    """Make one evaluation per frozen family; reuse intact cached predictions."""
    import tensorflow as tf
    from tensorflow import keras

    root = Path(project_root).resolve()
    folder = root / "reports/ep3"
    selection, protocol, hashes = verify_frozen(root)
    manifest_path = folder / "evaluacion_final.json"
    cache_path = folder / "predicciones_finales.npz"
    if manifest_path.exists():
        result = read_json(manifest_path)
        if (result["input_hashes"] != hashes or result["status"] != "complete"
                or sha256(cache_path) != result["predictions_sha256"]):
            raise ValueError("La evaluación guardada no coincide con los artefactos. Conservarla y revisar la causa.")
        with np.load(cache_path, allow_pickle=False) as cached:
            y = cached["y_test"]
            for family in ("MLP", "CNN"):
                metrics = metric_summary(y, cached[f"prob_{family}"])
                for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
                    if not np.isclose(metrics[key], result["models"][family][key], atol=1e-12):
                        raise ValueError("Las métricas guardadas no concuerdan con las predicciones.")
        print("Evaluación existente verificada. Se reutilizan las predicciones guardadas.", flush=True)
        export_evaluation(root, result)
        return result

    test_x, test_y = load_test(root, protocol["class_labels"])
    train = pd.read_csv(root / "data/raw/sign_mnist_train.csv")
    label_map = {label: i for i, label in enumerate(protocol["class_labels"])}
    y_full = np.asarray([label_map[int(v)] for v in train["label"]], dtype=np.int64)
    train_ids, val_ids, _, val_y = stratified_train_validation_split(
        np.arange(len(y_full), dtype=np.int64), y_full, random_state=protocol["seed"],
    )
    for ids, key in ((train_ids, "train_indices_sha256"), (val_ids, "validation_indices_sha256")):
        if hashlib.sha256(ids.tobytes()).hexdigest() != protocol[key]:
            raise ValueError("La partición de validación no reproduce la del entrenamiento.")
    val_x = train.iloc[val_ids, 1:].to_numpy(dtype=np.float32) / 255.0
    cache = {"y_test": test_y, "y_validation": val_y}
    models = {}
    for family in ("MLP", "CNN"):
        candidate = selection["models"][family]
        model = keras.models.load_model(root / candidate["path"], compile=False)
        if model.count_params() != candidate["parameters"]:
            raise ValueError("El número de parámetros difiere del manifiesto.")
        shape = (-1, 28, 28, 1) if family == "CNN" else (-1, 784)
        val_prob = predict_batches(model, val_x.reshape(shape))
        val_metrics = metric_summary(val_y, val_prob)
        if not np.isclose(val_metrics["f1_macro"], candidate["val_f1_macro"], atol=1e-7):
            raise ValueError("La recarga no reproduce el F1 de validación seleccionado.")
        start = time.perf_counter()
        probabilities = predict_batches(model, test_x.reshape(shape))
        seconds = time.perf_counter() - start
        summary = metric_summary(test_y, probabilities)
        models[family] = {
            "id": candidate["id"], **summary, "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "gap_accuracy_pp": 100 * (val_metrics["accuracy"] - summary["accuracy"]),
            "gap_f1_pp": 100 * (val_metrics["f1_macro"] - summary["f1_macro"]),
            "parameters": candidate["parameters"], "trainable_parameters": candidate["trainable_parameters"],
            "fit_seconds_original": candidate["fit_seconds"], "test_inference_seconds": seconds,
            "checkpoint_sha256": candidate["sha256"],
        }
        cache[f"prob_{family}"] = probabilities
        cache[f"val_prob_{family}"] = val_prob
        print(json.dumps({"model": family, "accuracy": summary["accuracy"],
                          "f1_macro": summary["f1_macro"], "errors": summary["errors"]}), flush=True)
    np.savez_compressed(cache_path, **cache)
    try:
        base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        snapshot = root / "BASE_COMMIT_EP3.txt"
        base_commit = snapshot.read_text(encoding="utf-8").strip() if snapshot.exists() else None
    result = {
        "status": "complete", "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": base_commit,
        "input_hashes": hashes, "predictions_sha256": sha256(cache_path),
        "evaluation_code_sha256": sha256(__file__), "seed": protocol["seed"],
        "versions": {name: version(name) for name in ("tensorflow", "keras", "numpy", "pandas", "scikit-learn")},
        "platform": platform.platform(), "python": platform.python_version(),
        "models": models, "class_names": protocol["class_names"],
        "scope": "Evaluación de los dos candidatos congelados. Sin fit ni reajuste por test. El test tiene uso histórico en EP1/EP2; no equivale a validación externa nueva.",
        "timing": "fit_seconds_original procede del entorno común de entrenamiento de Jenaro. La inferencia se mide por separado y no es un benchmark de latencia de producción.",
    }
    write_json(manifest_path, result)
    export_evaluation(root, result)
    return result


def export_evaluation(root, result):
    """Export class reports, confusion counts, errors and plots from cached outputs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    root = Path(root)
    folder, images = root / "reports/ep3", root / "images/ep3"
    images.mkdir(parents=True, exist_ok=True)
    names = result["class_names"]
    rows, class_rows, confusion_rows = [], [], []
    with np.load(folder / "predicciones_finales.npz", allow_pickle=False) as cache:
        y = cache["y_test"]
        for family, summary in result["models"].items():
            probabilities = cache[f"prob_{family}"]
            pred = probabilities.argmax(axis=1)
            cm = confusion_matrix(y, pred, labels=np.arange(24))
            p, r, f, support = precision_recall_fscore_support(y, pred, labels=np.arange(24), zero_division=0)
            rows.append({"model": family, **{k: v for k, v in summary.items() if not isinstance(v, (list, dict))},
                         "worst_class_f1": float(f.min()), "worst_class": names[int(f.argmin())]})
            for i, letter in enumerate(names):
                class_rows.append({"model": family, "class_index": i, "letter": letter, "precision": p[i],
                                   "recall": r[i], "f1": f[i], "support": int(support[i]),
                                   "correct": int(cm[i, i]), "errors": int(support[i] - cm[i, i])})
                for j in range(24):
                    if i != j and cm[i, j]:
                        confusion_rows.append({"model": family, "real": letter, "predicted": names[j], "count": int(cm[i, j])})
            pd.DataFrame(cm, index=names, columns=names).rename_axis("real").to_csv(folder / f"matriz_{family}.csv")
            pd.DataFrame({"test_index": np.arange(len(y)), "real": np.asarray(names)[y],
                          "predicted": np.asarray(names)[pred], "correct": pred == y,
                          "softmax_score": probabilities.max(axis=1),
                          "true_class_score": probabilities[np.arange(len(y)), y]}).to_csv(folder / f"predicciones_{family}.csv", index=False)
            (folder / f"clasificacion_{family}.txt").write_text(classification_report(
                y, pred, labels=np.arange(24), target_names=names, digits=6, zero_division=0), encoding="utf-8")
            fig, ax = plt.subplots(figsize=(11, 9))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names,
                        annot_kws={"size": 6}, cbar_kws={"label": "Imágenes"}, ax=ax)
            ax.set(xlabel="Clase predicha", ylabel="Clase real", title=f"{family} {summary['id']} - test oficial (7.172 imágenes)")
            fig.tight_layout()
            fig.savefig(images / f"matriz_{family}.png", dpi=180)
            plt.close(fig)
    pd.DataFrame(rows).to_csv(folder / "metricas_test_final.csv", index=False)
    classes = pd.DataFrame(class_rows)
    classes.to_csv(folder / "metricas_por_clase.csv", index=False)
    pd.DataFrame(confusion_rows).sort_values(["model", "count", "real", "predicted"], ascending=[True, False, True, True]).to_csv(folder / "confusiones_frecuentes.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for family, color in (("MLP", "#6A65A6"), ("CNN", "#168A94")):
        part = classes[classes.model == family]
        ax.plot(part.letter, part.f1, "o-", label=family, color=color)
    ax.set(ylim=(0, 1.04), ylabel="F1 por letra", xlabel="Letra real", title="Auditoría por clase - prueba oficial")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(images / "f1_por_clase.png", dpi=180)
    plt.close(fig)
