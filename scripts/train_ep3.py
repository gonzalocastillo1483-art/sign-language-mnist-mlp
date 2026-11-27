"""Run the nine controlled EP3 experiments using ONLY the original train CSV.

From the project root: python scripts/train_ep3.py --project-root .
Completed configurations are resumed only with the same protocol and input hash.
The official test CSV is never opened, hashed, loaded, or evaluated here.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sign_mlp.data import stratified_train_validation_split


CONFIGURATIONS = [
    {"id": "MLP-0", "modelo": "MLP", "cambio_controlado": "linea_base", "valor": "C_grande_EP1"},
    {"id": "MLP-1", "modelo": "MLP", "cambio_controlado": "dropout", "valor": 0.25},
    {"id": "MLP-2", "modelo": "MLP", "cambio_controlado": "L2", "valor": 0.0001},
    {"id": "MLP-3", "modelo": "MLP", "cambio_controlado": "batch_normalization", "valor": "activada"},
    {"id": "CNN-0", "modelo": "CNN", "cambio_controlado": "linea_base", "valor": "CNN_EP2"},
    {"id": "CNN-1", "modelo": "CNN", "cambio_controlado": "data_augmentation", "valor": "activada"},
    {"id": "CNN-2", "modelo": "CNN", "cambio_controlado": "batch_normalization", "valor": "activada"},
    {"id": "CNN-3", "modelo": "CNN", "cambio_controlado": "L2", "valor": 0.0001},
    {"id": "CNN-4", "modelo": "CNN", "cambio_controlado": "learning_rate", "valor": 0.0005},
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def load_training_only(project_root, seed):
    """Read one file; retain the exact existing per-class validation split."""
    path = Path(project_root) / "data/raw/sign_mnist_train.csv"
    frame = pd.read_csv(path)
    expected = list(range(9)) + list(range(10, 25))
    labels = sorted(int(label) for label in frame["label"].unique())
    if labels != expected or frame.shape[1] != 785 or frame.isna().any().any():
        raise ValueError("The original training CSV does not match the expected schema.")
    raw = frame.drop(columns="label").to_numpy(dtype=np.float32)
    if raw.min() < 0 or raw.max() > 255:
        raise ValueError("Training pixel values must be in [0, 255].")
    mapping = {label: index for index, label in enumerate(labels)}
    y = np.asarray([mapping[int(label)] for label in frame["label"]], dtype=np.int64)
    indices = np.arange(len(y), dtype=np.int64)
    train_indices, val_indices, _, _ = stratified_train_validation_split(
        indices, y, validation_size=0.2, random_state=seed,
    )
    images = raw / 255.0
    return {
        "X_train": images[train_indices], "X_val": images[val_indices],
        "y_train": y[train_indices], "y_val": y[val_indices],
        "class_labels": labels, "class_names": [chr(65 + label) for label in labels],
        "train_csv_sha256": sha256(path),
        "train_indices_sha256": hashlib.sha256(train_indices.tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(val_indices.tobytes()).hexdigest(),
    }


def reset_seed(seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def build_model(configuration, seed):
    """Only the named treatment differs from its family baseline."""
    layers = keras.layers
    factor = configuration["cambio_controlado"]
    l2 = keras.regularizers.L2(0.0001) if factor == "L2" else None
    use_bn = factor == "batch_normalization"

    def initializer(number):
        return keras.initializers.GlorotUniform(seed=seed + number)

    sequence = []
    if configuration["modelo"] == "MLP":
        sequence.append(layers.Input(shape=(784,), name="vector_784"))
        for number, units in enumerate((512, 256, 128), 1):
            sequence.append(layers.Dense(
                units, use_bias=True, kernel_initializer=initializer(number),
                kernel_regularizer=l2, name=f"dense_{number}",
            ))
            if use_bn:
                sequence.append(layers.BatchNormalization(name=f"bn_dense_{number}"))
            sequence.append(layers.Activation("relu", name=f"relu_dense_{number}"))
            if factor == "dropout":
                sequence.append(layers.Dropout(0.25, seed=seed + 100 + number,
                                               name=f"dropout_dense_{number}"))
        output_initializer = initializer(4)
    else:
        sequence.append(layers.Input(shape=(28, 28, 1), name="imagen_28x28"))
        if factor == "data_augmentation":
            sequence.extend([
                layers.RandomRotation(0.03, fill_mode="reflect", interpolation="bilinear",
                                      seed=seed + 201, name="augment_rotation"),
                layers.RandomTranslation(0.08, 0.08, fill_mode="reflect", interpolation="bilinear",
                                         seed=seed + 202, name="augment_translation"),
            ])
        for number, filters in enumerate((32, 64, 128), 1):
            sequence.append(layers.Conv2D(
                filters, 3, padding="same", use_bias=True,
                kernel_initializer=initializer(number), kernel_regularizer=l2,
                name=f"conv_{number}",
            ))
            if use_bn:
                sequence.append(layers.BatchNormalization(name=f"bn_conv_{number}"))
            sequence.append(layers.Activation("relu", name=f"relu_conv_{number}"))
            sequence.append(layers.MaxPooling2D(2, name=f"pool_{number}"))
            if number == 2:
                sequence.append(layers.Dropout(0.25, seed=seed + 102, name="dropout_conv"))
        sequence.extend([
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", kernel_initializer=initializer(4),
                         kernel_regularizer=l2, name="dense_128"),
            layers.Dropout(0.4, seed=seed + 104, name="dropout_dense"),
        ])
        output_initializer = initializer(5)
    sequence.append(layers.Dense(24, activation="softmax", kernel_initializer=output_initializer,
                                 name="salida_softmax"))
    model = keras.Sequential(sequence, name=configuration["id"].replace("-", "_"))
    learning_rate = 0.0005 if factor == "learning_rate" else 0.001
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.SparseCategoricalCrossentropy(name="predictive_loss")],
    )
    return model


class EpochTimer(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        logs["epoch_seconds"] = time.perf_counter() - self.started


def rank_key(row):
    return (-float(row["val_f1_macro"]), float(row["val_predictive_loss"]),
            int(row["parameters"]), row["id"])


def winners(rows):
    return {family: min((row for row in rows if row["modelo"] == family), key=rank_key)
            for family in ("MLP", "CNN") if any(row["modelo"] == family for row in rows)}


def export_table(rows, report_dir):
    current = winners(rows)
    table = []
    for row in rows:
        baseline = next(value for value in rows if value["id"] == row["modelo"] + "-0")
        value = dict(row)
        value["delta_val_f1_macro"] = row["val_f1_macro"] - baseline["val_f1_macro"]
        value["delta_val_predictive_loss"] = row["val_predictive_loss"] - baseline["val_predictive_loss"]
        value["is_selected_so_far"] = current[row["modelo"]]["id"] == row["id"]
        table.append(value)
    pd.DataFrame(table).to_csv(report_dir / "resultados_experimentos.csv", index=False)


def plot_learning_curves(history, configuration, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = np.arange(1, len(history["loss"]) + 1)
    for key, label in (("predictive_loss", "Train (durante ajuste)"),
                       ("val_predictive_loss", "Validación (inferencia)")):
        axes[0].plot(epochs, history[key], label=label)
    axes[0].set(title="Pérdida predictiva, sin penalización L2", xlabel="Época")
    axes[1].plot(epochs, history["accuracy"], label="Train")
    axes[1].plot(epochs, history["val_accuracy"], label="Validación")
    axes[1].set(title="Accuracy", xlabel="Época", ylim=(0, 1.02))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle(configuration["id"] + " | " + str(configuration["cambio_controlado"]))
    fig.tight_layout()
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


def run_experiments(project_root=ROOT, epochs=20, batch_size=128, seed=42):
    project_root = Path(project_root).resolve()
    intra_threads = min(4, os.cpu_count() or 1)
    tf.config.threading.set_intra_op_parallelism_threads(intra_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    report_dir = project_root / "reports/ep3"
    history_dir = report_dir / "histories"
    image_dir = project_root / "images/ep3"
    model_dir = project_root / "models/ep3"
    for directory in (report_dir, history_dir, image_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)
    data = load_training_only(project_root, seed)
    versions = {package: version(package) for package in
                ("tensorflow", "keras", "numpy", "pandas", "scikit-learn", "matplotlib")}
    protocol = {
        "runner_sha256": sha256(Path(__file__)),
        "seed": seed, "epochs_requested": epochs, "batch_size": batch_size,
        "configurations": CONFIGURATIONS, "versions": versions,
        "python": platform.python_version(), "platform": platform.platform(),
        "train_csv_sha256": data["train_csv_sha256"],
        "train_indices_sha256": data["train_indices_sha256"],
        "validation_indices_sha256": data["validation_indices_sha256"],
        "train_images": len(data["y_train"]), "validation_images": len(data["y_val"]),
        "normalization": "float32 pixels / 255.0", "class_labels": data["class_labels"],
        "class_names": data["class_names"], "test_opened": False,
        "initializer": "GlorotUniform, explicit seed=42+layer_number (base seed configurable)",
        "early_stopping": {"monitor": "val_predictive_loss", "patience": 4,
                           "min_delta": 0, "restore_best_weights": True},
        "reduce_lr": {"monitor": "val_predictive_loss", "patience": 2,
                      "min_delta": 0.0001, "factor": 0.5, "min_lr": 0.00001},
        "augmentation": {"rotation_factor": 0.03, "rotation_degrees": [-10.8, 10.8],
                         "translation_height_factor": 0.08, "translation_width_factor": 0.08,
                         "fill_mode": "reflect", "interpolation": "bilinear", "horizontal_flip": False},
        "L2": "0.0001 on hidden Dense kernels (MLP); Conv2D and Dense128 kernels (CNN); no biases/output penalty",
        "batch_normalization": "between hidden Dense/Conv and ReLU; keep biases; CNN Dense128 unchanged",
        "dropout": "MLP-1: 0.25 after each hidden ReLU; CNN all variants retain 0.25 after pool2 and 0.40 after Dense128",
        "selection_order": ["validation F1 macro descending", "validation predictive loss ascending",
                            "parameters ascending", "configuration ID ascending"],
        "checkpoint": "minimum validation predictive loss within each run; evaluated after .keras save/reload",
        "train_curve_semantics": "batch averages during optimization with Dropout/augmentation active; not clean end-of-epoch inference",
        "devices": [device.name + ":" + device.device_type for device in tf.config.list_physical_devices()],
        "threads": {"intra_op": intra_threads, "inter_op": 1},
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    state_path = report_dir / "experiment_state.json"
    rows = []
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        if old["protocol_fingerprint"] != fingerprint:
            raise ValueError("Existing experiments use a different protocol. Preserve them before starting a new run.")
        rows = old["completed_results"]
        for family, row in winners(rows).items():
            path = model_dir / (family.lower() + "_selected.keras")
            if not path.exists() or sha256(path) != row["model_sha256"]:
                raise ValueError("The saved current winner is missing or its hash changed.")
    reproducibility = dict(protocol, protocol_fingerprint=fingerprint,
                           runner_sha256=sha256(Path(__file__)), status="running")
    write_json(report_dir / "reproducibilidad.json", reproducibility)

    def progress(current=None, status="running"):
        state = {"protocol_fingerprint": fingerprint, "status": status,
                 "current_configuration": current, "completed_results": rows,
                 "updated_at_utc": datetime.now(timezone.utc).isoformat()}
        write_json(state_path, state)
        print(json.dumps({"event": "progress", "status": status, "current": current,
                          "completed": len(rows), "total": len(CONFIGURATIONS)}), flush=True)

    for configuration in CONFIGURATIONS:
        if any(row["id"] == configuration["id"] for row in rows):
            continue
        identifier = configuration["id"]
        progress(identifier)
        reset_seed(seed)
        model = build_model(configuration, seed)
        cnn = configuration["modelo"] == "CNN"
        X_train = data["X_train"].reshape(-1, 28, 28, 1) if cnn else data["X_train"]
        X_val = data["X_val"].reshape(-1, 28, 28, 1) if cnn else data["X_val"]
        stopping = keras.callbacks.EarlyStopping(monitor="val_predictive_loss", patience=4,
                                                  restore_best_weights=True, verbose=1)
        callbacks = [EpochTimer(), stopping,
                     keras.callbacks.ReduceLROnPlateau(monitor="val_predictive_loss", factor=0.5,
                                                       patience=2, min_delta=0.0001, min_lr=0.00001, verbose=1),
                     keras.callbacks.CSVLogger(str(history_dir / (identifier + ".csv")))]
        started = time.perf_counter()
        history = model.fit(X_train, data["y_train"], validation_data=(X_val, data["y_val"]),
                            epochs=epochs, batch_size=batch_size, shuffle=True,
                            callbacks=callbacks, verbose=2)
        fit_seconds = time.perf_counter() - started
        plot_learning_curves(history.history, configuration, image_dir / ("curvas_" + identifier + ".png"))
        fd, temporary_name = tempfile.mkstemp(prefix="ep3-" + identifier + "-", suffix=".keras")
        os.close(fd)
        candidate = Path(temporary_name)
        try:
            model.save(candidate, overwrite=True)
            loaded = keras.models.load_model(candidate)
            evaluation = loaded.evaluate(X_val, data["y_val"], batch_size=batch_size, verbose=0, return_dict=True)
            probabilities = loaded.predict(X_val, batch_size=batch_size, verbose=0)
            if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
                raise ValueError("Invalid saved-model probabilities.")
            original_probabilities = model.predict(X_val[:128], verbose=0)
            reloaded_probabilities = loaded.predict(X_val[:128], verbose=0)
            np.testing.assert_allclose(original_probabilities, reloaded_probabilities, rtol=1e-6, atol=1e-7)
            prediction = probabilities.argmax(axis=1)
            regularization = float(tf.add_n(loaded.losses).numpy()) if loaded.losses else 0.0
            row = dict(configuration, seed=seed, epochs_requested=epochs, batch_size=batch_size,
                       epochs_completed=len(history.history["loss"]),
                       best_epoch=int(stopping.best_epoch) + 1,
                       parameters=int(loaded.count_params()),
                       trainable_parameters=int(sum(np.prod(v.shape) for v in loaded.trainable_weights)),
                       fit_seconds=fit_seconds, mean_epoch_seconds=fit_seconds / len(history.history["loss"]),
                       val_accuracy=float(accuracy_score(data["y_val"], prediction)),
                       val_precision_macro=float(precision_score(data["y_val"], prediction, labels=np.arange(24), average="macro", zero_division=0)),
                       val_recall_macro=float(recall_score(data["y_val"], prediction, labels=np.arange(24), average="macro", zero_division=0)),
                       val_f1_macro=float(f1_score(data["y_val"], prediction, labels=np.arange(24), average="macro", zero_division=0)),
                       val_predictive_loss=float(evaluation["predictive_loss"]),
                       val_total_loss=float(evaluation["loss"]), val_regularization_loss=regularization,
                       learning_rate_initial=0.0005 if configuration["cambio_controlado"] == "learning_rate" else 0.001,
                       stopped_early=len(history.history["loss"]) < epochs,
                       model_sha256=sha256(candidate), saved_reload_verified=True)
            if abs(row["val_total_loss"] - row["val_predictive_loss"] - regularization) > 1e-4:
                raise ValueError("Predictive loss and regularization do not reconcile with total loss.")
            previous = winners(rows).get(configuration["modelo"])
            if previous is None or rank_key(row) < rank_key(previous):
                shutil.copyfile(candidate, model_dir / (configuration["modelo"].lower() + "_selected.keras"))
            rows.append(row)
            export_table(rows, report_dir)
            progress()
            print(json.dumps({"event": "configuration_complete", **row}), flush=True)
        finally:
            # Delete only this explicitly named temporary file, never a directory.
            candidate.unlink(missing_ok=True)
        del model, loaded
        gc.collect()

    selected = {}
    for family, row in winners(rows).items():
        path = model_dir / (family.lower() + "_selected.keras")
        selected[family] = {
            **row, "path": path.relative_to(project_root).as_posix(), "sha256": sha256(path),
            "input_shape": [28, 28, 1] if family == "CNN" else [784],
            "input_dtype": "float32", "normalization": "pixel / 255.0; grayscale",
            "output": "24-class softmax in class_names order",
            "class_labels": data["class_labels"], "class_names": data["class_names"],
            "history_path": (history_dir / (row["id"] + ".csv")).relative_to(project_root).as_posix(),
            "curve_path": (image_dir / ("curvas_" + row["id"] + ".png")).relative_to(project_root).as_posix(),
        }
        if selected[family]["sha256"] != row["model_sha256"]:
            raise ValueError("Final saved winner is not the evaluated candidate.")
    selection = {"status": "complete", "test_opened": False, "configurations_completed": len(rows),
                 "protocol_fingerprint": fingerprint, "criterion": protocol["selection_order"],
                 "models": selected, "frozen_before_test": True}
    write_json(report_dir / "seleccion_modelos.json", selection)
    reproducibility["status"] = "complete"
    reproducibility["selected_model_sha256"] = {family: row["sha256"] for family, row in selected.items()}
    write_json(report_dir / "reproducibilidad.json", reproducibility)
    progress(status="complete")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiments(args.project_root, args.epochs, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
