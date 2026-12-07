# Presentación conjunta EP3 y EFT

La presentación grupal usa diez minutos para cubrir las dos rúbricas. Las
láminas 1 a 3 incluyen el bloque de Gonzalo. El bloque de Jenaro tiene tres
diapositivas listas para integrar en la base. El bloque final de Jason está
en `archivos/Jason_EP3_Diapositivas_7_a_10.pptx`, con evaluación real y demo.
Los tres bloques están integrados en
[Presentacion_Grupal_EP3_EFT_Integrada.pptx](archivos/Presentacion_Grupal_EP3_EFT_Integrada.pptx).
Las láminas 1–3 se reconstruyeron de este contenido, sin acceso al diseño
de la copia en Spaces; las 4–6 mantienen los datos y las curvas de Jenaro.
El grupo debe revisar y ensayar el conjunto de diez minutos.

- Presentacion editable en Spaces: `page_dae7ac4904e4819195506bf43487e57d`.
- [Descargar base en formato PowerPoint](https://chatgpt.com/api/pages/page_dae7ac4904e4819195506bf43487e57d/download/pptx).
- [Descargar diapositivas 4 a 6 de Jenaro](archivos/Jenaro_EP3_Diapositivas_4_a_6.pptx).
- La version base incluye notas del presentador con responsable y tiempo.

## Diapositiva 1 - Problema y objetivo (Gonzalo, 00:00-00:55)

- Clasificar 24 letras estaticas ASL en imagenes de 28 x 28 pixeles.
- Reutilizar y optimizar el Pipeline de EP1 y EP2.
- Comparar una MLP optimizada con una CNN final.
- KPIs: F1 macro, accuracy, brecha de generalizacion, costo y explicabilidad.

Portada con el caso, el dataset y las dos arquitecturas.

## Diapositiva 2 - Pipeline Integrado y CRISP-DM (Gonzalo, 00:55-02:00)

- Negocio y datos: alcance, calidad y EDA.
- Preparacion: split estratificado, normalizacion y formato de entrada.
- Modelado: lineas base MLP/CNN, regularizacion y optimizacion.
- Evaluacion: validacion para elegir; test solo al final.
- Auditoria: errores, XAI, sesgos observables y limitaciones.
- Prototipo: una imagen de entrada y su letra predicha.

Visual: flujo horizontal con las etapas y sus evidencias.

## Diapositiva 3 - Datos, calidad y riesgos (Gonzalo, 02:00-03:15)

- 27.455 imagenes de entrenamiento y 7.172 de test oficial.
- 24 clases; J y Z no estan presentes porque requieren movimiento.
- 21.964 ejemplos de entrenamiento y 5.491 de validacion.
- Cero coincidencias exactas entre CSV. Los indices del split coinciden con
  el manifiesto de entrenamiento de Jenaro.
- La proporcion por letra cambia entre train y test hasta 3,458 puntos; E
  aumenta y R disminuye en el test oficial.
- No hay atributos demograficos para medir equidad entre grupos de personas.
- El alcance se limita a imagenes estaticas del dataset.

Visual: `images/ep3/distribucion_clases.png`.

## Diapositiva 4 - Regularizacion aplicada (Jenaro, 03:20-04:20)

- Referencias reentrenadas: arquitecturas MLP de EP1 y CNN de EP2.
- Factores comparados: Dropout, Batch Normalization, L2, aumento de datos y
  tasa de aprendizaje inicial. Early Stopping es comun a todas las corridas.
- Explicar que problema controla cada tecnica y por que se probo.

Visual: matriz tecnica-problema esperado.

## Diapositiva 5 - Optimizacion controlada (Jenaro, 04:20-05:25)

- Mantener el mismo split, semilla y criterio de evaluacion.
- Cambiar un hiperparametro a la vez respecto de la linea base.
- Seleccionar por F1 macro de validacion y desempatar por perdida predictiva
  de validacion, calculada sin penalizacion L2.
- Registrar tambien configuraciones que no mejoraron.
- No mirar test durante la seleccion.

Visual: tabla resumida desde `reports/ep3/resultados_experimentos.csv`.

## Diapositiva 6 - Configuraciones seleccionadas (Jenaro, 05:25-06:35)

- Mostrar la mejor configuracion MLP y la mejor CNN segun validacion.
- Comparar curvas de aprendizaje, perdida predictiva y costo de entrenamiento.
- Justificar cada hiperparametro elegido con evidencia.

Visual: curvas de aprendizaje y resumen de los dos candidatos, con los pesos
identificados en `reports/ep3/seleccion_modelos.json`.

## Diapositiva 7 - Evaluación final (Jason, 06:40–07:30)

Tabla real MLP-3 frente a CNN-2: accuracy 81,30 % / 98,84 % y F1 macro
0,7940 / 0,9893. La matriz CNN suma 7.172 imágenes y 7.089 aciertos.
Se explican filas, columnas y la brecha de validación-test.

## Diapositiva 8 - Errores y XAI (Jason, 07:30–08:25)

Las cuatro confusiones principales suman 79 de 83 errores. Grad-CAM CNN
y LIME MLP se aplican a las mismas seis imágenes. Se muestra #168 y se
reconoce la fidelidad local limitada de LIME, sin afirmar causalidad.

## Diapositiva 9 - Comparación y recomendación (Jason, 08:25–09:10)

CNN-2 mejora calidad, clases débiles y brechas; tiene menos parámetros y
mayor tiempo de entrenamiento. Se delimitan los riesgos y el alcance del
prototipo, sin afirmar equidad demográfica o generalización externa.

## Diapositiva 10 - Prototipo y cierre (Jason, 09:10–10:00)

Incluye 5 segundos de cambio al navegador, 20 de demo y 25 de cierre.
Mostrar #0 (G correcta) y #168 (G como H). El sistema permite también
cargar una imagen, con vista preprocesada y tres scores. Volver al cierre:
letras estáticas ASL, sin J/Z ni movimiento; siguiente paso, validación externa.

## Archivos de Jason y reglas de cierre

- [Cuatro diapositivas editables](archivos/Jason_EP3_Diapositivas_7_a_10.pptx).
- [Guion con demo y preguntas](GUION_JASON_EP3.md).
- [Cobertura de las dos pautas](../reports/ep3/cobertura_rubricas.md).
- La presentación original de Spaces sigue siendo una base; este cierre no
  afirma que esa copia se haya actualizado automáticamente.
- Revisar la integración de láminas 1–3 de Gonzalo, 4–6 de Jenaro y 7–10 de Jason.
- Verificar las cifras y ensayar los diez minutos, incluidas transiciones.
- Todos deben poder explicar el flujo completo y responder preguntas cruzadas.
