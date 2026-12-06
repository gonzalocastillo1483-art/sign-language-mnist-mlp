# Entrega del bloque de Jenaro para EP3 y EFT

## Estado

Las nueve configuraciones estan completas y seleccionadas sin abrir el test.
El manifiesto [seleccion_modelos.json](seleccion_modelos.json) tiene estado
`complete` y las huellas de los modelos guardados. Este bloque cierra las
secciones 5 y 6 del informe y las diapositivas 4 a 6 del guion.

| Arquitectura | Candidata | F1 macro val | CE predictiva val | Pesos de epoca | Totales / entrenables | Tiempo fit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MLP | MLP-3, BN | 1,000000 | 0,000100632 | 20 | 572.824 / 571.032 | 45,18 s |
| CNN | CNN-2, BN | 1,000000 | 0,000014559 | 18 | 244.248 / 243.800 | 325,07 s |

Las nueve corridas completaron 20 epocas. EarlyStopping no provoco parada
anticipada, pero restauro los mejores pesos. Se verifico la recarga de los
checkpoints y que sus hashes coinciden con el manifiesto final.

La [auditoría de Gonzalo](auditoria_datos.json) confirma que las huellas del CSV
de entrenamiento y de los índices ordenados de ambas particiones coinciden con
el [manifiesto de las corridas](reproducibilidad.json). Se usaron 21.964 imágenes
para entrenar y 5.491 para validar, con semilla 42 y cero índices compartidos.
Las evidencias para exponer están en el [guion](../../presentation/guion_ep3.md),
las [diapositivas 4 a 6](../../presentation/archivos/Jenaro_EP3_Diapositivas_4_a_6.pptx)
y las [curvas de las nueve corridas](../../images/ep3/).

## Contrato para Jason

La fuente numerica es [resultados_experimentos.csv](resultados_experimentos.csv).
La regla es F1 macro val descendente, CE predictiva val ascendente, parametros
ascendentes e ID. Dentro de cada corrida se guarda el checkpoint con menor
CE predictiva de validacion y se verifica su recarga. La perdida total puede
incluir L2; no sustituye a la CE predictiva para comparar configuraciones.

Ejemplo de dos niveles: CNN-1 alcanza accuracy val 100% en alguna epoca, pero
su checkpoint de menor CE es la epoca 18, con F1 macro 0,999620. La tabla
refleja los pesos restaurados, no el maximo de accuracy de toda la curva.
Despues se aplica el ranking entre configuraciones con el F1 de cada
checkpoint. No sustituir ese resultado por el mejor accuracy historico.

Antes de continuar, comprobar `status: complete` en
`seleccion_modelos.json` y la coincidencia de hashes y configuraciones. El
bloque de Jenaro no abre el CSV de test. Esta entrega no incluye una nueva
evaluacion de test ni selecciona modelos utilizando sus resultados.
La auditoría de datos de Gonzalo revisó el CSV oficial para control de calidad
y distribución de clases. La evaluación predictiva de los candidatos queda
para el bloque de Jason.

Carga de los modelos finales, despues de comprobar el cierre del manifiesto:

```python
import json
from pathlib import Path
from tensorflow import keras

project_root = Path.cwd()  # Ejecutar desde la raiz del proyecto.
report_dir = project_root / "reports" / "ep3"
selection = json.loads((report_dir / "seleccion_modelos.json").read_text(encoding="utf-8"))
if selection["status"] != "complete":
    raise RuntimeError("La seleccion por validacion aun no esta cerrada")
protocol = json.loads((report_dir / "reproducibilidad.json").read_text(encoding="utf-8"))
class_names = protocol["class_names"]
mlp = keras.models.load_model(project_root / "models/ep3/mlp_selected.keras", compile=False)
cnn = keras.models.load_model(project_root / "models/ep3/cnn_selected.keras", compile=False)
```

Las 24 salidas usan el orden `class_names` del manifiesto: A a I y K a Y. Un
indice de salida no equivale directamente al codigo alfabetico original. Las
entradas son float32 normalizado por 255: MLP `(N, 784)`, CNN `(N, 28, 28, 1)`.
`compile=False` permite cargar para inferencia sin depender del estado de las
metricas y del optimizador del entrenamiento.

## Explicabilidad y limites

La CNN conserva las capas `conv_3`, `relu_conv_3` y `salida_softmax`. Se
verifico la carga con `compile=False` y un Grad-CAM 7 x 7 finito sobre una
muestra de validacion, usando tanto `conv_3` como `relu_conv_3`. No se utilizo
ninguna imagen de test en esa comprobacion. La funcion `gradcam_heatmap` de
`src/sign_mlp/evaluate.py` recorre las capas con `training=False`, desactiva
augmentation y Dropout y usa las estadisticas de inferencia de BN. Jason
debe elegir la clase objetivo e interpretar los resultados en su auditoria.

En las variantes nuevas la activacion ReLU es una capa separada. Un Feature
Map tomado de `conv_3` corresponde a la salida anterior a ReLU y, si existe,
anterior a BN. Para extraer activaciones despues de ReLU, como en la CNN de
EP2, puede utilizarse `relu_conv_3`. Rotular el punto de extraccion. Grad-CAM explica una
puntuacion de clase y no demuestra causalidad.

La saturacion de F1 en validacion hace necesario el desempate por CE; no prueba
igual rendimiento externo. Reportar tambien resultados negativos, costos y la
limitacion de haber utilizado una sola semilla.
