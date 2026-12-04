# Presentación conjunta EP3 y EFT

La presentación grupal usa diez minutos para cubrir las dos rúbricas. Las
láminas 1 a 3 incluyen el bloque de Gonzalo. El bloque de Jenaro tiene tres
diapositivas listas para integrar en la base. Las cifras de evaluación final
se agregan después de que Jason evalúe los candidatos congelados.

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

## Diapositiva 7 - Evaluacion final (Jason, 06:40-07:30)

- Ejecutar test solo despues de congelar las configuraciones.
- Comparar accuracy, precision, recall y F1 macro.
- Analizar matriz de confusion y metricas por clase.
- Separar claramente lineas base historicas y resultados EP3.

Visual pendiente: tabla final y matriz de confusion.

## Diapositiva 8 - Auditoria, errores y XAI (Jason, 07:30-08:20)

- Revisar clases debiles y confusiones frecuentes.
- Usar Grad-CAM para observar regiones influyentes en la CNN.
- Aplicar una tecnica para MLP si es viable o declarar la asimetria.
- No presentar un mapa de calor como prueba causal.

Visual pendiente: ejemplos correctos, incorrectos y mapas XAI.

## Diapositiva 9 - MLP versus CNN y modelo final (Jason, 08:20-09:20)

- Comparar desempeno, generalizacion, parametros, tiempo y explicabilidad.
- Elegir el modelo por el conjunto de criterios, no solo por accuracy.
- Explicar el costo o limitacion aceptada al hacer la recomendacion.

Visual: tabla de decision con el modelo recomendado destacado.

## Diapositiva 10 - Evaluacion critica y cierre (Jason, 09:20-10:00)

- Fortalezas: Pipeline modular, trazable y comparable.
- Limitaciones: dataset controlado, letras estaticas, sin J/Z ni atributos
  demograficos suficientes.
- Mejora futura: validacion externa, mas diversidad y monitoreo.
- Cierre: modelo recomendado y razon tecnica en una frase.

Visual: recomendacion, principal limitacion y siguiente paso.

## Reglas de cierre

- Ensayar con cronometro; los cambios de expositor consumen cinco segundos.
- Sustituir todo texto marcado como pendiente por evidencia real.
- Verificar que PPT, informe, notebook y README muestren las mismas cifras.
- Los tres integrantes deben poder explicar el Pipeline completo.
