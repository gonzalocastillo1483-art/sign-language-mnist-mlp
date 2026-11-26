# Informe tecnico EP3: optimizacion y auditoria del Pipeline de lenguaje de senas

**Integrantes:** Gonzalo Castillo, Jenaro Marin y Jason Aguilera  
**Asignatura:** TLY1102 - Tecnicas Avanzadas de Machine Learning I  
**Problema:** clasificacion multiclase de 24 letras estaticas del alfabeto ASL  
**Dataset:** Sign Language MNIST  
**Rama de trabajo:** `ep3-optimizacion`

> **Estado del documento:** base tecnica completa para EP3. Los resultados de
> EP1 y EP2 se presentan como evidencia historica verificada. Las tablas
> marcadas como **Pendiente EP3** deben completarse con salidas reales del
> notebook antes de la entrega. No deben reemplazarse con valores estimados.

## 1. Problema de negocio, objetivos y KPIs

### 1.1 Problema de negocio

El proyecto estudia un prototipo de clasificacion automatica de imagenes de
manos que representan letras estaticas del alfabeto ASL. Una aplicacion
posible es apoyar herramientas educativas o interfaces de accesibilidad que
necesiten reconocer una letra aislada dentro de condiciones controladas.

El alcance no corresponde a un traductor completo de lengua de senas. El
dataset no incluye movimiento, palabras, contexto linguistico ni las letras J
y Z. Tampoco permite afirmar rendimiento con camaras, personas o condiciones
ambientales externas.

### 1.2 Objetivo general

Optimizar y auditar el Pipeline Integrado desarrollado en EP1 y EP2,
comparando una MLP optimizada y una CNN final bajo condiciones comparables,
para seleccionar la alternativa con mejor capacidad predictiva,
generalizacion, interpretabilidad y trazabilidad.

### 1.3 Objetivos especificos

1. Reutilizar un Pipeline modular de carga, EDA, preprocesamiento,
   modelamiento, regularizacion, entrenamiento, evaluacion, auditoria y
   optimizacion.
2. Evaluar tecnicas de regularizacion mediante experimentos controlados.
3. Ajustar hiperparametros modificando una variable a la vez.
4. Seleccionar configuraciones con validacion, sin utilizar el test para
   decidir hiperparametros.
5. Auditar metricas globales y por clase, errores, sesgos observables y
   explicabilidad.
6. Comparar MLP y CNN y justificar el modelo final con evidencia.

### 1.4 KPIs

| KPI | Proposito | Criterio de lectura |
| --- | --- | --- |
| F1 macro de test | Metrica predictiva principal | Da el mismo peso a cada una de las 24 letras. |
| Accuracy de test | Rendimiento global | Complementa F1, pero no se usa sola para seleccionar el modelo. |
| F1 minimo por clase | Riesgo de clases debiles | Identifica letras con desempeno sustancialmente menor al promedio. |
| Brecha validacion-test | Generalizacion | Una brecha menor indica comportamiento mas consistente entre particiones. |
| `val_loss` | Seleccion durante entrenamiento | Permite elegir configuraciones sin consultar el test. |
| Parametros y tiempo de entrenamiento | Costo tecnico | Se reportan como restricciones, no como unica medida de eficiencia. |
| Auditoria XAI | Transparencia | Revisa si las regiones destacadas son coherentes con la mano y sus contornos. |

Los umbrales finales se interpretan respecto de las lineas base historicas y
no como garantias de uso real. La evidencia externa es necesaria antes de un
despliegue.

## 2. Fuentes de datos, preparacion y EDA

### 2.1 Fuente y formato

Sign Language MNIST contiene dos archivos CSV. Cada fila incluye una columna
`label` y 784 intensidades que representan una imagen de 28 x 28 pixeles en
escala de grises.

- Archivo de entrenamiento original: 27.455 imagenes.
- Test oficial: 7.172 imagenes.
- Clases: 24 letras, desde A-I y K-Y.
- J y Z no aparecen porque requieren movimiento.

### 2.2 Particiones reutilizadas

Se conserva la division estratificada con semilla 42 utilizada anteriormente:

| Particion | Imagenes | Uso |
| --- | ---: | --- |
| Entrenamiento | 21.964 | Ajuste de parametros del modelo. |
| Validacion | 5.491 | Seleccion de configuraciones y control del entrenamiento. |
| Test oficial | 7.172 | Evaluacion final despues de seleccionar la configuracion. |

Mantener estas particiones permite comparar configuraciones sin introducir un
cambio adicional en los datos.

### 2.3 Preprocesamiento

1. Lectura de CSV y separacion de etiqueta y pixeles.
2. Remapeo de las etiquetas existentes a indices contiguos entre 0 y 23.
3. Normalizacion de pixeles desde 0-255 al intervalo 0-1.
4. Entrada MLP como vector de 784 valores.
5. Entrada CNN como tensor `(28, 28, 1)`.
6. Division estratificada y conservacion del test oficial.

### 2.4 EDA y calidad de datos

El EDA debe confirmar antes del entrenamiento:

- cantidad de filas y columnas;
- ausencia de etiquetas inesperadas;
- rango valido de pixeles;
- distribucion y soporte de cada clase;
- ejemplos representativos por letra;
- duplicados exactos o posibles similitudes entre particiones;
- diferencias visibles entre train y test.

La distribucion por clase no debe describirse simplemente como equilibrada sin
mostrar sus conteos. Para EP3 se conservara una tabla y un grafico con soporte
por clase.

La auditoria ejecutada sobre los CSV reales verifico:

| Control | Resultado |
| --- | ---: |
| Valores nulos en train/test | 0 / 0 |
| Rango de pixeles en ambas particiones | 0-255 |
| Filas exactas duplicadas en train/test | 0 / 0 |
| Hashes de imagen compartidos entre train y test | 0 |
| Hashes con etiquetas conflictivas | 0 |
| Clase con menor soporte en train | E, 957 imagenes |
| Clase con mayor soporte en train | R, 1.294 imagenes |
| Razon entre soporte maximo y minimo | 1,3521 |
| Mayor diferencia de proporcion train-test | 3,458 puntos porcentuales |

Aunque no se detectaron duplicados exactos ni coincidencias de imagen entre
los CSV, la composicion por letra cambia entre train y test. La letra E pasa de
3,49% en train a 6,94% en test, mientras R baja de 4,71% a 2,01%. Esto ayuda a
explicar por que una validacion interna alta no garantiza el mismo resultado
en el test oficial y justifica usar F1 macro, metricas por clase y matrices de
confusion ademas de accuracy.

Las evidencias quedan versionadas en `reports/ep3/auditoria_datos.json`,
`reports/ep3/comparacion_distribuciones.csv`,
`images/ep3/distribucion_clases.png` e
`images/ep3/distribucion_train_test.png`. Los hashes SHA-256 de ambos CSV
permiten verificar que todos trabajan con la misma copia de los datos.

## 3. Metodologia CRISP-DM

| Fase | Aplicacion en el proyecto |
| --- | --- |
| Comprension del negocio | Delimitar el reconocimiento de letras estaticas y definir KPIs. |
| Comprension de los datos | Analizar clases, calidad, rango, soporte y limitaciones del dataset. |
| Preparacion | Normalizar, remapear etiquetas y generar entradas MLP y CNN. |
| Modelamiento | Construir, regularizar y optimizar MLP y CNN. |
| Evaluacion | Comparar metricas, curvas, errores, sesgos observables y XAI. |
| Despliegue | Proponer empaquetado reproducible; no desplegar sin validacion externa. |

CRISP-DM se utiliza como marco iterativo. Los hallazgos de auditoria pueden
obligar a volver a preparacion o modelamiento, por ejemplo si una clase tiene
errores sistematicos o Grad-CAM destaca regiones irrelevantes.

## 4. Arquitectura del Pipeline Integrado

El flujo completo es:

```text
CSV originales
  -> validacion de esquema y EDA
  -> normalizacion y remapeo
  -> split estratificado
  -> entrada MLP / entrada CNN
  -> regularizacion y entrenamiento
  -> seleccion por validacion
  -> evaluacion unica en test
  -> auditoria por clase y XAI
  -> comparacion y recomendacion final
```

### 4.1 Modularidad

- `src/sign_mlp/data.py`: carga, normalizacion, remapeo y particiones.
- `src/sign_mlp/model.py`: construccion de MLP.
- `src/sign_mlp/cnn.py`: construccion de CNN y callbacks.
- `src/sign_mlp/evaluate.py`: metricas, visualizaciones y explicabilidad.
- `notebooks/04_sign_language_mnist_ep3_pipeline.ipynb`: integracion y
  documentacion reproducible.
- `reports/ep3/`: tablas, metricas y decisiones de seleccion.
- `images/ep3/`: curvas, matrices, comparaciones y XAI.

### 4.2 Control de fuga de informacion

Las decisiones de hiperparametros se toman con entrenamiento y validacion. El
test oficial se consulta una sola vez para las configuraciones seleccionadas.
La seleccion basada repetidamente en test produciria fuga de informacion y
una estimacion demasiado optimista.

### 4.3 Reproducibilidad

Se registra semilla 42, versiones de dependencias, configuraciones, numero de
epocas, batch, tiempo, hashes de datos y criterio de seleccion. TensorFlow
puede producir pequenas diferencias entre entornos aun usando la misma
semilla; por eso cada resultado debe identificar su corrida.

La auditoria de Gonzalo registra automaticamente el esquema, los hashes de los
CSV, la normalizacion `x / 255.0`, el soporte por clase y la regla que reserva
el test para la evaluacion final. Se reproduce con:

```powershell
python scripts\auditar_datos_ep3.py --project-root .
```

## 5. Regularizacion

### 5.1 Linea base historica

La CNN de EP2 ya incluye:

- Dropout 0,25 despues del segundo bloque convolucional;
- Dropout 0,40 antes de la salida;
- Early Stopping sobre `val_loss`;
- ReduceLROnPlateau;
- restauracion de los mejores pesos.

La MLP historica seleccionada no utiliza Dropout, lo que entrega una base util
para medir el efecto de regularizacion adicional.

### 5.2 Tecnicas a evaluar

| Tecnica | Hipotesis | Precaucion |
| --- | --- | --- |
| Dropout | Puede reducir dependencia entre activaciones. | Un valor alto puede causar subajuste. |
| Early Stopping | Evita continuar cuando `val_loss` deja de mejorar. | La paciencia se mantiene fija al comparar. |
| Data Augmentation | Puede mejorar robustez ante pequenas variaciones. | No se usa flip horizontal sin justificar su efecto semantico. |
| Batch Normalization | Puede estabilizar activaciones y entrenamiento. | Se compara con igual presupuesto de epocas. |
| L2 | Penaliza pesos grandes y puede mejorar generalizacion. | Se prueba una intensidad pequena y documentada. |

Las transformaciones de augmentation propuestas son rotacion, traslacion y
zoom moderados. Deben conservar la legibilidad de la sena.

> **Pendiente EP3 - Jenaro:** documentar las tecnicas realmente ejecutadas y
> retirar de esta tabla cualquier tecnica que no tenga evidencia experimental.

## 6. Optimizacion controlada e hiperparametros

### 6.1 Protocolo experimental

1. Mantener datos, split, semilla, batch y presupuesto de epocas.
2. Cambiar un hiperparametro a la vez respecto de la linea base.
3. Registrar todas las configuraciones, incluyendo resultados peores.
4. Seleccionar por F1 macro de validacion y `val_loss`.
5. Usar brecha de generalizacion, parametros y tiempo como criterios
   secundarios.
6. Evaluar el test solo despues de congelar la configuracion elegida.

El plan versionado se encuentra en `reports/ep3/plan_experimentos.csv`.

### 6.2 Resultados de optimizacion

| ID | Modelo | Cambio | F1 macro validacion | `val_loss` | Parametros | Tiempo | Estado |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MLP-0 | MLP | Linea base EP1 | 1,0000 | 0,00244 | 569.240 | 31,45 s | Historico |
| MLP-1 | MLP | Dropout 0,25 | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |
| MLP-2 | MLP | L2 0,0001 | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |
| MLP-3 | MLP | Batch Normalization | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |
| CNN-0 | CNN | Linea base EP2 | 1,0000 | 0,0000243 | 243.352 | 137,20 s | Historico |
| CNN-1 | CNN | Data Augmentation | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |
| CNN-2 | CNN | Batch Normalization | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |
| CNN-3 | CNN | L2 0,0001 | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |
| CNN-4 | CNN | Learning rate 0,0005 | Pendiente | Pendiente | Pendiente | Pendiente | EP3 |

Los valores historicos no son resultados nuevos de EP3. Sirven como linea base
y deben conservar su procedencia.

> **Pendiente EP3 - Jenaro:** reemplazar los campos pendientes desde
> `reports/ep3/resultados_experimentos.csv`, incluir curvas y escribir la
> justificacion de las dos configuraciones seleccionadas antes de test.

## 7. Evaluacion y auditoria del modelo

### 7.1 Resultados historicos verificados

| Metrica | MLP C_grande EP1 | CNN EP2 |
| --- | ---: | ---: |
| Parametros | 569.240 | 243.352 |
| Accuracy de test | 79,71% | 98,03% |
| Precision macro | 0,7783 | 0,9804 |
| Recall macro | 0,7859 | 0,9773 |
| F1 macro | 0,7760 | 0,9786 |
| Brecha validacion-test | 20,29 pp | 1,97 pp |

La CNN historica mejora accuracy en 18,32 puntos porcentuales y F1 macro en
0,2025. Tambien utiliza 57,25% menos parametros. Los tiempos historicos fueron
medidos en entornos distintos, por lo que no demuestran por si solos una
ventaja de velocidad.

### 7.2 Metricas requeridas para EP3

- Accuracy, precision macro, recall macro y F1 macro.
- Matriz de confusion.
- Precision, recall, F1 y soporte por clase.
- Curvas de entrenamiento y validacion.
- Brecha entre validacion y test.
- Tiempo y numero de parametros.
- ROC-AUC multiclase solo si se calcula correctamente con probabilidades y
  esquema one-vs-rest; no es la metrica principal.

### 7.3 Errores historicos

En la corrida CNN de EP2, las clases con menor F1 fueron T, R y X. Las
confusiones mas frecuentes fueron T como X, R como V y X como T. Esta evidencia
orienta la auditoria, pero EP3 debe recalcularla para el modelo final.

> **Pendiente EP3 - Jason:** completar resultados de los modelos seleccionados,
> matriz, errores por clase y ejemplos representativos desde la corrida EP3.

### 7.4 Sesgos observables y no observables

La auditoria puede medir diferencias por clase, soporte, error y confianza. No
puede medir equidad por edad, genero, tono de piel u otros grupos porque el
dataset no incorpora metadatos demograficos suficientes.

Riesgos relevantes:

- exclusiones J y Z por requerir movimiento;
- imagenes pequenas y en escala de grises;
- posible dependencia de condiciones de captura del dataset;
- rendimiento desigual entre letras visualmente similares;
- falta de validacion con personas, camaras, fondos e iluminaciones externas;
- riesgo de presentar ASL como si representara todas las lenguas de senas.

Medidas propuestas:

- reportar metricas por clase, no solo accuracy;
- recolectar un set externo con consentimiento y diversidad documentada;
- evaluar condiciones de iluminacion, fondo y dispositivo;
- monitorear clases debiles y abstenerse cuando la confianza sea baja;
- mantener supervision humana en aplicaciones sensibles;
- comunicar claramente el alcance y las limitaciones.

## 8. Explicabilidad

La CNN utiliza Grad-CAM para identificar regiones relacionadas con el puntaje
de una clase. Se debe revisar si el mapa destaca la mano y sus contornos o si
depende de regiones de fondo. Grad-CAM es una aproximacion visual; no prueba
causalidad ni representa una medida de confianza.

Para comparar interpretabilidad con la MLP puede incorporarse SHAP, LIME o una
tecnica de atribucion equivalente sobre los 784 pixeles. Si no se implementa,
el informe debe reconocer esa asimetria y no afirmar que ambas arquitecturas
fueron auditadas con el mismo nivel de explicabilidad.

> **Pendiente EP3 - Jason:** generar XAI para aciertos, errores y clases
> debiles del modelo final, e interpretar al menos un caso en que el mapa sea
> coherente y uno que revele una posible limitacion.

## 9. Comparacion MLP-CNN y seleccion del modelo final

### 9.1 Criterios de seleccion

La recomendacion final integra:

1. F1 macro y accuracy de test.
2. F1 de las clases mas debiles.
3. Brecha de generalizacion.
4. Estabilidad de curvas.
5. Parametros y costo de entrenamiento.
6. Evidencia XAI y resultados de auditoria.
7. Alcance etico y riesgo de uso fuera del dataset.

### 9.2 Recomendacion preliminar

Con la evidencia historica, la CNN es la candidata preliminar porque supera a
la MLP en metricas de test, reduce la brecha de generalizacion y utiliza menos
parametros. Esta conclusion debe confirmarse con los experimentos EP3 bajo un
protocolo comun.

| Criterio | MLP optimizada EP3 | CNN final EP3 |
| --- | ---: | ---: |
| Accuracy test | Pendiente | Pendiente |
| F1 macro test | Pendiente | Pendiente |
| Peor F1 por clase | Pendiente | Pendiente |
| Brecha validacion-test | Pendiente | Pendiente |
| Parametros | Pendiente | Pendiente |
| Tiempo controlado | Pendiente | Pendiente |
| XAI | Pendiente | Pendiente |

> **Pendiente EP3 - Jason:** completar la tabla y reemplazar la recomendacion
> preliminar por la seleccion definitiva, sin basarse unicamente en accuracy.

## 10. Evaluacion critica, etica y conclusiones

### 10.1 Fortalezas del Pipeline

- reutiliza funciones modulares y datos versionados;
- mantiene test separado para la evaluacion final;
- conserva trazabilidad entre configuraciones y resultados;
- integra regularizacion, auditoria y explicabilidad;
- permite comparar MLP y CNN bajo el mismo problema.

### 10.2 Limitaciones

- el 100% de validacion historico y la caida en test sugieren revisar
  similitud entre ejemplos y distribucion de particiones;
- las corridas historicas se ejecutaron en entornos distintos;
- no existe validacion externa ni datos en movimiento;
- no hay atributos demograficos para una auditoria de equidad completa;
- seleccionar repetidamente por test produciria fuga de informacion;
- el modelo clasifica letras aisladas y no interpreta lenguaje.

### 10.3 Oportunidades de mejora

- repetir configuraciones con varias semillas y reportar dispersion;
- incorporar validacion externa reservada;
- calibrar probabilidades y definir un umbral de abstencion;
- estudiar augmentation semanticamente seguro;
- monitorear errores por clase y cambios de distribucion;
- documentar un protocolo de versionado del modelo y datos.

### 10.4 Conclusion base

EP3 transforma las entregas anteriores en un Pipeline auditable: reutiliza el
problema, controla la optimizacion, separa seleccion de evaluacion e integra
metricas, errores, XAI y riesgos. La evidencia historica favorece a la CNN,
pero la seleccion final se cerrara solo despues de completar los experimentos
nuevos y verificar que la mejora se mantiene bajo condiciones comparables.

## 11. Reproducibilidad y aportes

### 11.1 Ejecucion

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ep3.txt
```

Abrir y ejecutar:

```text
notebooks/04_sign_language_mnist_ep3_pipeline.ipynb
```

### 11.2 Responsables

| Integrante | Bloque principal |
| --- | --- |
| Gonzalo Castillo | Problema, KPIs, datos, CRISP-DM, Pipeline, sesgos y reproducibilidad. |
| Jenaro Marin | Regularizacion, experimentacion controlada y seleccion por validacion. |
| Jason Aguilera | Evaluacion final, auditoria, XAI, comparacion y modelo recomendado. |

Los tres integrantes deben revisar el notebook completo, las cifras del
informe y la presentacion, y estar preparados para preguntas cruzadas.

El bloque de Gonzalo esta completado y versionado. Jenaro puede comenzar desde
el plan experimental sin volver a preparar ni dividir los datos. Jason debe
usar las configuraciones congeladas por validacion y considerar los cambios de
distribucion por clase al interpretar las metricas finales.

## Referencias internas

- `reports/jenaro_entrenamiento.json`: configuraciones y resultados MLP EP1.
- `reports/jenaro_integracion_test.json`: evaluacion MLP en test.
- `output/jason_ep2/reports/cnn_metrics.json`: evaluacion CNN EP2.
- `output/jason_ep2/reports/mlp_cnn_comparison_exact.csv`: comparacion
  historica.
- `reports/ep3/plan_experimentos.csv`: experimentos nuevos planificados.
- `reports/ep3/auditoria_datos.json`: controles de calidad, duplicados,
  trazabilidad y distribucion.
- `reports/ep3/comparacion_distribuciones.csv`: soporte y porcentaje por letra
  en train y test.
- `reports/ep3/README.md`: reglas y evidencias requeridas.
