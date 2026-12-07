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
El cierre incorpora evaluacion final, auditoria, XAI y demo de Jason.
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


# Jason: preserve previous cells and replace the former final placeholders.
notebook["cells"] = notebook["cells"][:15]
notebook["cells"].insert(0, markdown("""
## Ejecución local y en Google Colab

Local: instalar `requirements-ep3.txt` desde la raíz y ejecutar todas las celdas.
En Colab: ejecutar la primera celda para descargar la rama pública del proyecto
e instalar los requisitos antes de importar las bibliotecas.
Los modelos, datos y predicciones oficiales vienen incluidos. La evaluación
verifica las huellas y reutiliza las predicciones, sin reentrenar.

Para una nueva etapa de investigación, usar una copia separada del proyecto.
No reajustar estos candidatos a partir de sus errores de test.
"""))
notebook["cells"].insert(1, code("""
import sys
from pathlib import Path
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    import subprocess, os
    # El repositorio público incluye código, pesos y datos de esta entrega.
    # Se descarga en una carpeta nueva; no se modifican archivos en Drive.
    project = Path('/content/sign-language-mnist-ep3')
    if not (project / 'scripts/evaluar_ep3.py').is_file():
        if project.exists():
            raise FileExistsError('La carpeta existe con otra versión. Usa un entorno nuevo para conservarla.')
        subprocess.run([
            'git', 'clone', '--depth', '1', '--branch', 'ep3-optimizacion',
            'https://github.com/gonzalocastillo1483-art/sign-language-mnist-mlp.git',
            str(project),
        ], check=True)
    os.chdir(project)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r',
                    str(project / 'requirements-ep3.txt')], check=True)
    print('Proyecto preparado en', Path.cwd())
else:
    print('Ejecución local. Se conserva el entorno instalado.')
"""))
notebook["cells"].extend([
    markdown("""
## 5. Evaluación final y auditoría - Jason

MLP-3 y CNN-2 se seleccionaron usando validación. Comprobamos las huellas
de los modelos y CSV antes de evaluar. El manifiesto de selección se conserva
como registro histórico anterior a test; `evaluacion_final.json` registra
la evaluación posterior. El test ya tuvo uso histórico en EP1/EP2 y no
constituye una muestra externa nueva.
"""),
    code("""
sys.path.insert(0, str(ROOT / 'src'))
from sign_mlp.final_evaluation import evaluate_frozen
evaluation = evaluate_frozen(ROOT)
final_metrics = pd.read_csv(REPORT_DIR / 'metricas_test_final.csv')
display(final_metrics[['model','id','accuracy','precision_macro','recall_macro','f1_macro',
                       'gap_accuracy_pp','parameters','fit_seconds_original','errors']])
"""),
    code("""
per_class = pd.read_csv(REPORT_DIR / 'metricas_por_clase.csv')
confusions = pd.read_csv(REPORT_DIR / 'confusiones_frecuentes.csv')
for family in ['MLP', 'CNN']:
    print(family, '- clases con menor F1')
    display(per_class[per_class.model == family].sort_values('f1').head(5))
    display(confusions[confusions.model == family].head(6))
    display(Image(filename=str(IMAGE_DIR / f'matriz_{family}.png'), width=850))
display(Image(filename=str(IMAGE_DIR / 'f1_por_clase.png'), width=900))
"""),
    markdown("""
### Lectura de los resultados

CNN: 7.089 aciertos y 83 errores, accuracy 98,84 % y F1 macro 0,989336.
MLP: 5.831 aciertos y 1.341 errores, accuracy 81,30 % y F1 macro 0,793959.
La brecha de accuracy validación-test es 1,16 pp en CNN y 18,70 pp en MLP.
La matriz usa filas reales y columnas predichas. G como H (21), T como X
(21), H como G (19) y N como M (18) explican 79 de los 83 errores CNN.
La validación perfecta de ambas redes no garantiza test perfecto.

ROC-AUC macro OVR se calcula con probabilidades y las 24 clases, sin convertir
predicciones duras en scores. Es complementario a F1 y la auditoría por clase.
Ocho errores CNN y 245 errores MLP tienen score softmax de al menos 0,9.
Ese umbral es descriptivo: no se ajustó como política de abstención usando test.
"""),
    markdown("""
## 6. Explicabilidad de ambas redes

Grad-CAM explica logits CNN en `relu_conv_3` (7x7) en modo inferencia.
LIME explica el score de la clase predicha MLP con 49 bloques de 4x4 píxeles,
1.600 perturbaciones, ocultamiento negro, kernel 0,25 y semilla 42.
Se usan las mismas seis imágenes: primer acierto y primer error de las tres
clases CNN con menor F1 (G, H y T). La selección sirve para inspección
cualitativa y no estima la fidelidad XAI de toda la población.
"""),
    code("""
REGENERAR_XAI = False
if REGENERAR_XAI:
    subprocess.run([sys.executable, str(ROOT / 'scripts/auditar_xai_ep3.py'),
                    '--project-root', str(ROOT)], check=True, cwd=ROOT)
cases_xai = pd.read_csv(REPORT_DIR / 'casos_xai.csv')
display(cases_xai[['test_index','real','cnn_predicted','mlp_predicted','lime_surrogate_r2',
                  'lime_local_prediction','lime_network_prediction']])
display(Image(filename=str(IMAGE_DIR / 'auditoria_xai.png'), width=950))
"""),
    markdown("""
### Interpretación y límites XAI

En test #0 (G correcta), Grad-CAM destaca regiones próximas a los dedos y
al contorno de la mano. En #168 (G predicha H), el mapa incluye dedos,
muñeca y regiones periféricas. Cambiar la clase objetivo cambia el mapa:
una región resaltada no garantiza que la decisión sea correcta.

LIME obtiene R² local entre 0,173 y 0,410 y sus predicciones locales difieren
de los scores de la red. Esa fidelidad limitada impide presentar sus colores
como una explicación precisa del MLP. El ocultamiento negro puede crear
imágenes alejadas del dominio. Mejorar o contrastar la explicación con
validación es un trabajo futuro; no se ocultó este resultado negativo.

Ningún mapa demuestra causalidad, calibración de confianza o equidad.
La escala de Grad-CAM es relativa por imagen; no comparar su brillo entre casos.
"""),
    markdown("""
## 7. Comparación, sesgos y modelo recomendado

La recomendación es CNN-2: mayor F1 macro, menor brecha y mejor peor F1
por clase (G: 0,9424, frente a R: 0,3255 en MLP). Usa 244.248 parámetros
totales frente a 572.824. El costo aceptado es mayor tiempo de entrenamiento:
325,07 frente a 45,18 segundos, medidos por Jenaro en el mismo entorno.
La inferencia de esta evaluación se mide aparte y no equivale a latencia
de producción. Menos parámetros no garantiza menor tiempo de entrenamiento.

La auditoría observa diferencias por letra y cambios de soporte train-test.
No hay atributos demográficos para estimar equidad por personas. Se requiere
una muestra externa con consentimiento, diversidad y separación por persona,
revisar G/H, T/X y N/M y definir la abstención usando validación independiente.
El prototipo reconoce letras estáticas ASL; no traduce lengua de señas.
"""),
    code("""
recommendation = json.loads((REPORT_DIR / 'modelo_recomendado.json').read_text(encoding='utf-8'))
display(pd.Series(recommendation['evidence'], name='CNN recomendada').to_frame())
"""),
    markdown("""
## 8. Prototipo funcional

El mismo predictor acepta una imagen de archivo o un ejemplo del test.
La etiqueta real se muestra solo como referencia, sin entrar al modelo.
El ejemplo #0 muestra un acierto y #168 un error. Son ejemplos elegidos
para demostrar funcionamiento y límites; la evaluación completa usa 7.172 imágenes.

Para probar un PNG/JPG, reemplazar `IMAGE_PATH` por su ruta. El sistema
orienta la imagen según EXIF, convierte a gris, redimensiona a 28x28 y divide
por 255. No detecta ni recorta manos automáticamente.
"""),
    code("""
from sign_mlp.demo import DemoPredictor
from IPython.display import HTML
demo = DemoPredictor(ROOT)
IMAGE_PATH = None  # Ejemplo en Colab: '/content/mi_mano.png'
if IMAGE_PATH:
    result = demo.predict_file(IMAGE_PATH)
    display(HTML('<img width="180" style="image-rendering:pixelated" src="'+result['processed_image']+'">'))
    display(pd.DataFrame(result['top3']))
    print('Predicción:', result['predicted'], '| score no calibrado')
else:
    for index in [0, 168]:
        result = demo.predict_test(index)
        display(HTML('<img width="150" style="image-rendering:pixelated" src="'+result['processed_image']+'">'))
        print('Test', index, '| real:', result['actual'], '| predicha:', result['predicted'],
              '|', 'acierto' if result['correct'] else 'error')
        display(pd.DataFrame(result['top3']))
"""),
    markdown("""
## 9. Conclusiones y trazabilidad

El flujo integra carga, EDA, preparación, modelamiento, entrenamiento,
regularización, optimización, evaluación y auditoría. La CNN-2 supera a
MLP-3 en este test y protocolo; la conclusión no implica superioridad universal.
Las nueve corridas, incluidas las negativas, permanecen documentadas.
El registro `evaluacion_final.json` conserva versiones, pesos, CSV y huellas
de las predicciones; `protocolo_xai.json` identifica cómo se generaron los mapas.
El modelo puede ser confiado y equivocarse. Antes de uso externo se necesita
otra evaluación con imágenes y personas nuevas y una política de monitoreo.

En una sesión Colab se verifica la lectura e inferencia al ejecutar este
notebook. La evidencia entregada de ejecución corresponde al entorno local
registrado; no se presenta como una corrida en Colab.

Pendientes humanos: ensayo oral grupal, revisión final de la
presentación integrada y respaldo de la variante declarada ante el docente.
"""),
])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook generado: {OUTPUT}")
