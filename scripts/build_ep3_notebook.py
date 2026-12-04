"""Genera el notebook base reproducible de la EP3."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "04_sign_language_mnist_ep3_pipeline.ipynb"


def markdown(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.x"},
    },
    "cells": [],
}

notebook["cells"] = [
    markdown(
        """
# EP3 y EFT - Pipeline integrado de clasificacion ASL

**Equipo:** Gonzalo Castillo, Jenaro Marin y Jason Aguilera  
**Problema:** clasificacion de 24 letras estaticas ASL con Sign Language MNIST

Este notebook reutiliza EP1 y EP2. Incluye trazabilidad, datos, EDA,
referencias historicas y los experimentos de optimizacion de la EP3.
La evaluacion final de los candidatos queda a cargo de Jason.
"""
    ),
    markdown(
        """
## 1. Problema, objetivo y KPIs - Gonzalo

El objetivo es seleccionar entre una MLP optimizada y una CNN final usando
F1 macro, accuracy, desempeno por clase, brecha de generalizacion, costo
tecnico y evidencia de explicabilidad. El alcance corresponde a letras
estaticas ASL, no a traduccion de lenguaje de senas.

La variante EFT conserva las 24 letras estaticas (A-I y K-Y) y el split
estratificado propio 80/20 con semilla 42 sobre el CSV original. La prueba
oficial se conserva como referencia comun.
"""
    ),
    code(
        """
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path.cwd().resolve()
for candidate in [ROOT, ROOT.parent, ROOT.parent.parent]:
    if (candidate / "data" / "raw" / "sign_mnist_train.csv").exists():
        ROOT = candidate
        break
else:
    raise FileNotFoundError("No se encontro la raiz del proyecto con data/raw.")

sys.path.insert(0, str(ROOT))

from src.sign_mlp.data import (
    label_to_letter,
    prepare_sign_mnist_data,
    read_sign_mnist_frames,
)

REPORT_DIR = ROOT / "reports" / "ep3"
IMAGE_DIR = ROOT / "images" / "ep3"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
print(f"Raiz: {ROOT}")
print(f"Semilla: {SEED}")
"""
    ),
    markdown(
        """
## 2. Carga, calidad y EDA - Gonzalo

Se reutilizan los CSV originales y la division estratificada con semilla 42.
El test oficial se mantiene separado para la evaluacion final.
"""
    ),
    code(
        """
train_df, test_df = read_sign_mnist_frames(ROOT / "data" / "raw")
prepared = prepare_sign_mnist_data(ROOT / "data" / "raw", random_state=SEED)

quality = {
    "train_original": int(len(train_df)),
    "test_oficial": int(len(test_df)),
    "columnas_train": int(train_df.shape[1]),
    "nulos_train": int(train_df.isna().sum().sum()),
    "nulos_test": int(test_df.isna().sum().sum()),
    "pixel_min": int(train_df.drop(columns=["label"]).min().min()),
    "pixel_max": int(train_df.drop(columns=["label"]).max().max()),
    "clases": int(train_df["label"].nunique()),
    "split_train": int(len(prepared["X_train"])),
    "split_validation": int(len(prepared["X_val"])),
    "split_test": int(len(prepared["X_test"])),
    "semilla": SEED,
}

with (REPORT_DIR / "calidad_datos.json").open("w", encoding="utf-8") as file:
    json.dump(quality, file, indent=2, ensure_ascii=False)

pd.Series(quality, name="valor").to_frame()
"""
    ),
    code(
        """
distribution = (
    train_df["label"]
    .value_counts()
    .sort_index()
    .rename_axis("label")
    .reset_index(name="imagenes")
)
distribution["letra"] = distribution["label"].map(label_to_letter)
distribution.to_csv(REPORT_DIR / "distribucion_clases.csv", index=False)

plt.figure(figsize=(12, 4.5))
sns.barplot(data=distribution, x="letra", y="imagenes", color="#168A94")
plt.title("Distribucion de clases en el entrenamiento original")
plt.xlabel("Letra ASL")
plt.ylabel("Imagenes")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "distribucion_clases.png", dpi=180)
plt.show()
"""
    ),
    code(
        """
from scripts.auditar_datos_ep3 import audit_data

data_audit = audit_data(ROOT)
distribution_comparison = pd.read_csv(
    REPORT_DIR / "comparacion_distribuciones.csv"
)

largest_shifts = (
    distribution_comparison
    .assign(abs_diferencia_pp=lambda frame: frame["diferencia_pp"].abs())
    .sort_values("abs_diferencia_pp", ascending=False)
    .head(8)
)

pd.DataFrame({
    "indicador": [
        "duplicados exactos train",
        "duplicados exactos test",
        "hashes compartidos train-test",
        "indices compartidos train-validacion",
        "particion coincide con manifiesto de entrenamiento",
        "razon maximo/minimo en train",
        "mayor cambio de soporte train-test (pp)",
    ],
    "valor": [
        data_audit["calidad"]["filas_exactas_duplicadas_train"],
        data_audit["calidad"]["filas_exactas_duplicadas_test"],
        data_audit["calidad"]["hashes_imagen_compartidos_train_test"],
        data_audit["particion"]["shared_row_indices"],
        data_audit["particion"]["matches_training_manifest"],
        data_audit["distribucion"]["razon_max_min_train"],
        data_audit["distribucion"]["max_diferencia_train_test_pp"],
    ],
})
"""
    ),
    markdown(
        """
### Interpretacion de la auditoria de datos

- No se detectaron filas exactas duplicadas ni hashes de imagen compartidos
  entre los CSV de train y test.
- El soporte de train no es perfectamente uniforme: la razon entre la clase
  con mas y menos imagenes es 1,35.
- La composicion por clase cambia entre train y test. La mayor diferencia es
  cercana a 3,46 puntos porcentuales, por lo que F1 macro y metricas por clase
  son necesarias ademas de accuracy.
- E aumenta 3,46 puntos porcentuales y R disminuye 2,71 en el test oficial.
- Los hashes SHA-256 de ambos CSV y de los indices del split quedan registrados.
  La comparacion con el manifiesto verifica que los experimentos utilizaron
  los mismos datos de entrenamiento e indices.

**Estado del bloque Gonzalo:** datos, EDA, KPIs, CRISP-DM, Pipeline, riesgos y
reproducibilidad completados.
"""
    ),
    markdown(
        """
## 3. CRISP-DM y Pipeline Integrado - Gonzalo

1. Comprension del negocio: alcance y KPIs del prototipo.
2. Comprension de datos: carga, EDA, calidad y riesgos.
3. Preparacion: split reproducible, normalizacion y entrada de MLP y CNN.
4. Modelamiento: entrenamiento, regularizacion y seleccion por validacion.
5. Evaluacion: prueba oficial del candidato congelado, auditoria y XAI.
6. Despliegue: prototipo con una imagen de entrada y su letra predicha.

La prueba oficial tiene resultados historicos en el proyecto. Se usa para
comparar las corridas, y una muestra externa aportaria evidencia de
generalizacion adicional.
"""
    ),
    code(
        """
mlp_test = json.loads((ROOT / "reports" / "jenaro_integracion_test.json").read_text(encoding="utf-8"))
mlp_training = json.loads((ROOT / "reports" / "jenaro_entrenamiento.json").read_text(encoding="utf-8"))
cnn_metrics = json.loads((ROOT / "output" / "jason_ep2" / "reports" / "cnn_metrics.json").read_text(encoding="utf-8"))

historical = pd.DataFrame([
    {
        "modelo": "MLP C_grande EP1",
        "parametros": mlp_training["resultados_validacion"][0]["parametros"],
        "accuracy_test": mlp_test["test_accuracy"],
        "precision_macro": mlp_test["test_precision_macro"],
        "recall_macro": mlp_test["test_recall_macro"],
        "f1_macro": mlp_test["test_f1_macro"],
        "brecha_pp": mlp_test["gap_validacion_test_pp"],
    },
    {
        "modelo": "CNN EP2",
        "parametros": cnn_metrics["parameters"],
        "accuracy_test": cnn_metrics["test_accuracy_check"],
        "precision_macro": cnn_metrics["test_precision_macro"],
        "recall_macro": cnn_metrics["test_recall_macro"],
        "f1_macro": cnn_metrics["test_f1_macro"],
        "brecha_pp": (cnn_metrics["validation_accuracy"] - cnn_metrics["test_accuracy_check"]) * 100,
    },
])
historical
"""
    ),
    code(
        """
ax = historical.set_index("modelo")[["accuracy_test", "f1_macro"]].mul(100).plot(
    kind="bar", figsize=(8, 4.5), color=["#168A94", "#17324D"]
)
ax.set_title("Lineas base historicas de EP1 y EP2")
ax.set_ylabel("Porcentaje")
ax.set_xlabel("")
ax.set_ylim(0, 105)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(IMAGE_DIR / "comparacion_historica.png", dpi=180)
plt.show()
"""
    ),
    markdown(
        """
## 4. Regularizacion y optimizacion - Jenaro

Se repiten dos referencias y se comparan con siete variantes, cambiando un
factor por variante y manteniendo la particion estratificada de la EP2
(semilla 42). El script de entrenamiento utiliza solo el CSV de entrenamiento
para construir los conjuntos de ajuste y validacion.

Se clasifica cada arquitectura por F1 macro de validacion y, en caso de empate,
por entropia cruzada predictiva de validacion. La penalizacion L2 se registra
aparte para comparar la misma perdida predictiva en las nueve configuraciones.
"""
    ),
    code(
        """
import subprocess

# Cambia a True para ejecutar el script y generar los resultados que falten.
REENTRENAR_EP3 = False
if REENTRENAR_EP3:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_ep3.py"), "--project-root", str(ROOT)],
        cwd=ROOT,
        check=True,
    )

resultados_path = REPORT_DIR / "resultados_experimentos.csv"
seleccion_path = REPORT_DIR / "seleccion_modelos.json"
if not (resultados_path.is_file() and seleccion_path.is_file()):
    raise FileNotFoundError(
        "Faltan resultados de la EP3. Descarga la rama actualizada o activa REENTRENAR_EP3."
    )

resultados_ep3 = pd.read_csv(resultados_path)
seleccion_ep3 = json.loads(seleccion_path.read_text(encoding="utf-8"))
if seleccion_ep3["status"] != "complete" or len(resultados_ep3) != seleccion_ep3["configurations_completed"]:
    raise ValueError("La busqueda EP3 no esta completa.")

columnas_ep3 = [
    "id", "cambio_controlado", "valor", "val_accuracy", "val_precision_macro",
    "val_recall_macro", "val_f1_macro", "val_predictive_loss", "best_epoch",
    "epochs_completed", "parameters", "fit_seconds",
]
resultados_ep3[columnas_ep3]
"""
    ),
    markdown(
        """
### Candidatos congelados con validacion

El manifiesto contiene los dos candidatos, sus metricas y las huellas de los
pesos entregados para la evaluacion posterior. Las curvas por configuracion
se conservan en `images/ep3/`.
"""
    ),
    code(
        """
from IPython.display import Image, display

candidatos_ep3 = pd.DataFrame(seleccion_ep3["models"].values())
display(candidatos_ep3[["modelo", "id", "val_f1_macro", "val_predictive_loss", "path", "sha256"]])
for ruta_curva in candidatos_ep3["curve_path"]:
    display(Image(filename=str(ROOT / ruta_curva)))
"""
    ),
    markdown(
        """
## 5. Evaluacion, auditoria y XAI - Jason

Una vez seleccionadas las dos configuraciones, evaluar en test y exportar:

- accuracy, precision, recall y F1 macro;
- matriz de confusion y metricas por clase;
- brecha de generalizacion;
- ejemplos correctos e incorrectos;
- Grad-CAM para CNN y XAI para MLP cuando sea viable;
- auditoria de sesgos observables y limitaciones de equidad.
"""
    ),
    markdown(
        """
### Pendiente de implementacion de Jason

- Completar `metricas_test_final.csv` y `metricas_por_clase.csv`.
- Generar matrices, errores frecuentes y visualizaciones XAI.
- Comparar MLP y CNN sin basarse unicamente en accuracy.
- Justificar el modelo final y actualizar el informe.
"""
    ),
    markdown(
        """
## 6. Etica, limitaciones y cierre - Revision grupal

El dataset no incluye atributos demograficos suficientes para afirmar equidad
entre grupos de personas. La auditoria puede medir diferencias por letra y
tipo de error, pero debe declarar esta limitacion.

El modelo reconoce letras estaticas ASL en condiciones del dataset. No
traduce lenguaje de senas, no reconoce J o Z y no debe desplegarse sin
validacion externa con consentimiento, diversidad y supervision humana.
"""
    ),
    markdown(
        """
## 7. Lista de cierre

- [ ] Todas las celdas ejecutan sin errores.
- [x] Las configuraciones se seleccionaron con validacion.
- [ ] El test se uso despues de congelar los modelos.
- [ ] Informe, notebook, README y PPT muestran los mismos resultados.
- [ ] Las tablas indican fuente, corrida y semilla.
- [ ] Se analizaron clases debiles, sesgos observables y XAI.
- [ ] Los tres integrantes dominan el Pipeline completo.
"""
    ),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook generado: {OUTPUT}")
