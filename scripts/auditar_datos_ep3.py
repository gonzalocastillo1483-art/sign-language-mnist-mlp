"""Auditoria reproducible de datos para el bloque de Gonzalo en la EP3."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sign_mlp.data import stratified_train_validation_split


EXPECTED_LABELS = list(range(0, 9)) + list(range(10, 25))
LABEL_TO_LETTER = {
    label: chr(ord("A") + label) for label in EXPECTED_LABELS
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_hashes(frame: pd.DataFrame, pixel_columns: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(
        frame[pixel_columns], index=False, categorize=False
    ).astype("uint64")


def audit_split(labels, train_csv_hash: str, manifest_path: Path) -> dict:
    """Reproduce the row split and compare its fingerprints with the training run."""
    indices = np.arange(len(labels), dtype=np.int64)
    train, validation, _, _ = stratified_train_validation_split(indices, labels)
    overlap = len(np.intersect1d(train, validation))
    if overlap or len(np.union1d(train, validation)) != len(indices):
        raise ValueError("Training and validation must partition all training rows.")

    def index_hash(values):
        return hashlib.sha256(values.astype("<i8", copy=False).tobytes()).hexdigest()

    fingerprints = {
        "train_csv_sha256": train_csv_hash,
        "train_indices_sha256": index_hash(train),
        "validation_indices_sha256": index_hash(validation),
        "train_images": len(train),
        "validation_images": len(validation),
    }
    matches = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        matches = all(manifest.get(key) == value for key, value in fingerprints.items())
    return {
        **fingerprints,
        "shared_row_indices": overlap,
        "matches_training_manifest": matches,
    }


def audit_data(project_root: Path) -> dict:
    project_root = project_root.resolve()
    raw_dir = project_root / "data" / "raw"
    report_dir = project_root / "reports" / "ep3"
    image_dir = project_root / "images" / "ep3"
    report_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    train_path = raw_dir / "sign_mnist_train.csv"
    test_path = raw_dir / "sign_mnist_test.csv"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    pixel_columns = [column for column in train.columns if column != "label"]
    if len(pixel_columns) != 784:
        raise ValueError(f"Se esperaban 784 columnas de pixeles y hay {len(pixel_columns)}.")
    if list(train.columns) != list(test.columns):
        raise ValueError("Train y test no tienen el mismo esquema.")

    labels_train = sorted(train["label"].unique().tolist())
    labels_test = sorted(test["label"].unique().tolist())
    if labels_train != EXPECTED_LABELS or labels_test != EXPECTED_LABELS:
        raise ValueError("Las etiquetas no coinciden con las 24 clases ASL esperadas.")

    train_hash = _image_hashes(train, pixel_columns)
    test_hash = _image_hashes(test, pixel_columns)
    train_hash_set = set(train_hash.tolist())
    test_hash_set = set(test_hash.tolist())
    shared_hashes = train_hash_set.intersection(test_hash_set)

    train_hash_table = pd.DataFrame(
        {"hash_imagen": train_hash, "label": train["label"]}
    )
    test_hash_table = pd.DataFrame(
        {"hash_imagen": test_hash, "label": test["label"]}
    )
    combined_hash_table = pd.concat(
        [train_hash_table, test_hash_table], ignore_index=True
    )
    conflicting_hashes = int(
        (combined_hash_table.groupby("hash_imagen")["label"].nunique() > 1).sum()
    )

    train_counts = train["label"].value_counts().sort_index()
    test_counts = test["label"].value_counts().sort_index()
    distribution = pd.DataFrame(
        {
            "label": EXPECTED_LABELS,
            "letra": [LABEL_TO_LETTER[label] for label in EXPECTED_LABELS],
            "train_imagenes": [int(train_counts[label]) for label in EXPECTED_LABELS],
            "test_imagenes": [int(test_counts[label]) for label in EXPECTED_LABELS],
        }
    )
    distribution["train_porcentaje"] = (
        distribution["train_imagenes"] / len(train) * 100
    )
    distribution["test_porcentaje"] = (
        distribution["test_imagenes"] / len(test) * 100
    )
    distribution["diferencia_pp"] = (
        distribution["test_porcentaje"] - distribution["train_porcentaje"]
    )
    distribution.to_csv(
        report_dir / "comparacion_distribuciones.csv", index=False
    )
    train_csv_hash = sha256_file(train_path)
    split = audit_split(
        train["label"].to_numpy(), train_csv_hash, report_dir / "reproducibilidad.json"
    )

    audit = {
        "particion": split,
        "esquema": {
            "filas_train": int(len(train)),
            "filas_test": int(len(test)),
            "columnas": int(train.shape[1]),
            "columnas_pixeles": len(pixel_columns),
            "clases_train": len(labels_train),
            "clases_test": len(labels_test),
            "etiquetas": labels_train,
        },
        "calidad": {
            "nulos_train": int(train.isna().sum().sum()),
            "nulos_test": int(test.isna().sum().sum()),
            "pixel_min_train": int(train[pixel_columns].min().min()),
            "pixel_max_train": int(train[pixel_columns].max().max()),
            "pixel_min_test": int(test[pixel_columns].min().min()),
            "pixel_max_test": int(test[pixel_columns].max().max()),
            "filas_exactas_duplicadas_train": int(train.duplicated().sum()),
            "filas_exactas_duplicadas_test": int(test.duplicated().sum()),
            "imagenes_duplicadas_train": int(train_hash.duplicated().sum()),
            "imagenes_duplicadas_test": int(test_hash.duplicated().sum()),
            "hashes_imagen_compartidos_train_test": int(len(shared_hashes)),
            "filas_train_con_hash_compartido": int(train_hash.isin(shared_hashes).sum()),
            "filas_test_con_hash_compartido": int(test_hash.isin(shared_hashes).sum()),
            "hashes_con_etiquetas_conflictivas": conflicting_hashes,
        },
        "distribucion": {
            "clase_train_min": LABEL_TO_LETTER[int(train_counts.idxmin())],
            "soporte_train_min": int(train_counts.min()),
            "clase_train_max": LABEL_TO_LETTER[int(train_counts.idxmax())],
            "soporte_train_max": int(train_counts.max()),
            "razon_max_min_train": round(
                float(train_counts.max() / train_counts.min()), 4
            ),
            "max_diferencia_train_test_pp": round(
                float(distribution["diferencia_pp"].abs().max()), 4
            ),
        },
        "trazabilidad": {
            "sha256_train": train_csv_hash,
            "sha256_test": sha256_file(test_path),
            "semilla_split": 42,
            "normalizacion": "x / 255.0",
            "uso_test": "solo evaluacion final despues de seleccionar por validacion",
        },
    }

    with (report_dir / "auditoria_datos.json").open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2, ensure_ascii=False)

    x = np.arange(len(distribution))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(
        x - width / 2,
        distribution["train_porcentaje"],
        width,
        label="Train original",
        color="#168A94",
    )
    ax.bar(
        x + width / 2,
        distribution["test_porcentaje"],
        width,
        label="Test oficial",
        color="#17324D",
    )
    ax.set_xticks(x, distribution["letra"])
    ax.set_ylabel("Porcentaje de la particion")
    ax.set_xlabel("Letra ASL")
    ax.set_title("Comparacion de distribucion de clases: train y test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(image_dir / "distribucion_train_test.png", dpi=180)
    plt.close(fig)

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    audit = audit_data(args.project_root)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
