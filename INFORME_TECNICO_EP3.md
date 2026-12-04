# Informe técnico EP3 y EFT de clasificación de letras estáticas ASL

**Integrantes:** Gonzalo Castillo, Jenaro Marin y Jason Aguilera  
**Asignatura:** TLY1102 - Tecnicas Avanzadas de Machine Learning I  
**Problema:** clasificacion multiclase de 24 letras estaticas del alfabeto ASL  
**Dataset:** Sign Language MNIST  
**Rama de trabajo:** `ep3-optimizacion`

> **Estado del documento:** bloques de datos y experimentacion completados.
> La evaluacion final de los dos candidatos congelados, la auditoria de
> errores y el cierre grupal quedan pendientes.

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
| F1 macro y perdida predictiva de validacion | Seleccion de variantes | Se prioriza F1 macro y se desempata por menor entropia cruzada predictiva, calculada sin penalizacion L2. |
| Parametros y tiempo de entrenamiento | Costo tecnico | Se reportan como restricciones, no como unica medida de eficiencia. |
| Auditoria XAI | Transparencia | Revisa si las regiones destacadas son coherentes con la mano y sus contornos. |

Los umbrales finales se interpretan respecto de las lineas base historicas y
no como garantias de uso real. La evidencia externa es necesaria antes de un
despliegue.

### 1.5 Variante propia para la EFT

Se conserva la continuidad con las evaluaciones anteriores mediante Sign Language
MNIST y las 24 clases estaticas A-I y K-Y. La variante adopta una particion
estratificada propia del CSV original (80 % entrenamiento y 20 % validacion,
semilla 42) y conserva la prueba oficial. Ambas arquitecturas comparten la
particion. La fuente requiere respaldo de la validacion docente y la variante
debe quedar declarada ante el docente.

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
| Indices de fila compartidos entre entrenamiento y validacion | 0 |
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
confusion ademas de accuracy. E sube 3,46 puntos porcentuales y R baja 2,71.
La verificacion por hash detecta imagenes exactas. Para estudiar similitud
visual o fotos distintas de una misma persona se requieren otros controles.

Las evidencias quedan versionadas en `reports/ep3/auditoria_datos.json`,
`reports/ep3/comparacion_distribuciones.csv`,
`images/ep3/distribucion_clases.png` e
`images/ep3/distribucion_train_test.png`. Los hashes SHA-256 de ambos CSV
permiten verificar que todos trabajan con la misma copia de los datos.
Las huellas de los indices de entrenamiento y validacion coinciden con el
manifiesto de las nueve corridas (`reports/ep3/reproducibilidad.json`).

## 3. Metodologia CRISP-DM

| Fase | Aplicacion en el proyecto |
| --- | --- |
| Comprension del negocio | Delimitar el reconocimiento de letras estaticas y definir KPIs. |
| Comprension de los datos | Analizar clases, calidad, rango, soporte y limitaciones del dataset. |
| Preparacion | Normalizar, remapear etiquetas y generar entradas MLP y CNN. |
| Modelamiento | Construir, regularizar y optimizar MLP y CNN. |
| Evaluacion | Comparar metricas, curvas, errores, sesgos observables y XAI. |
| Despliegue | Integrar el candidato final en un prototipo que recibe una imagen, aplica el preprocesamiento y entrega la letra predicha. |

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
  -> demostracion del prototipo: imagen de entrada y letra predicha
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
test oficial se usa despues de congelar los candidatos de esta etapa. Como
el equipo ya reporto resultados historicos sobre el mismo test, la comparacion
es interna al proyecto. Un conjunto externo aportaria evidencia nueva sobre
generalizacion.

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

### 5.1 Referencias y comparacion controlada

Se reutilizan la arquitectura MLP C_grande de EP1 y la CNN de EP2 como punto de
partida. Sus resultados historicos se conservan como antecedentes. Para medir
los cambios de EP3, MLP-0 y CNN-0 se entrenan de nuevo con el mismo protocolo
que sus variantes; los tiempos y metricas historicos no sustituyen esas dos
corridas de referencia.

La CNN base conserva Dropout 0,25 tras el segundo pooling y 0,40 antes de la
salida. La MLP base no incorpora Dropout. Las variantes cambian una tecnica o
un hiperparametro respecto de su referencia de la misma arquitectura, sin
acumular las mejoras de experimentos anteriores.

### 5.2 Tecnicas y efectos que se contrastan

| Tecnica | Configuraciones | Hipotesis y evidencia requerida |
| --- | --- | --- |
| Dropout | MLP-1 frente a MLP-0 | Anular activaciones durante entrenamiento puede reducir coadaptacion. Se contrastan curvas y metricas de validacion; no se presupone una mejora. |
| L2 | MLP-2 frente a MLP-0; CNN-3 frente a CNN-0 | Penalizar pesos grandes puede reducir complejidad. Se separa la perdida predictiva de la penalizacion para que la comparacion sea justa. |
| Batch Normalization | MLP-3 frente a MLP-0; CNN-2 frente a CNN-0 | Normalizar activaciones puede estabilizar el entrenamiento. Se registran tambien su costo y parametros adicionales. |
| Data Augmentation | CNN-1 frente a CNN-0 | Una politica moderada de transformaciones durante train puede mejorar tolerancia a variaciones. El efecto corresponde a la politica completa, no a una transformacion aislada. |
| Early Stopping | Protocolo comun | Monitoriza validacion y restaura mejores pesos. Al mantenerse fijo no se afirma haber medido su efecto aislado frente a entrenar sin el callback. |
| ReduceLROnPlateau | Protocolo comun | Reduce el paso de aprendizaje ante estancamiento; se registra lo ocurrido, distinguiendo configuracion de ejecucion efectiva. |

En MLP-1 se aplica Dropout 0,25 despues de cada una de las tres capas ocultas
(512, 256 y 128 neuronas). MLP-2 penaliza solo los kernels de esas capas
ocultas. CNN-3 penaliza los kernels de las tres convoluciones y Dense 128.
L2 vale 0,0001; no penaliza sesgos ni la salida softmax.

MLP-3 incorpora Batch Normalization entre cada Dense oculta y ReLU. CNN-2 la
incorpora entre cada convolucion y ReLU, sin agregarla a Dense 128. Se
conservan los sesgos para que el factor de cambio sea incorporar BN.

CNN-1 activa una politica fija de rotacion con factor 0,03 (hasta unos 10,8
grados en cada sentido) y traslacion 0,08 en ambos ejes (hasta unos 2,24
pixeles). Usa relleno reflect e interpolacion bilineal, sin flip. El efecto se
atribuye a esta politica conjunta; no se separa cuanto aporta cada operacion.

Dropout y aumento de datos operan durante entrenamiento; validacion se evalua
sin esas perturbaciones. Una curva de validacion mejor que train puede
reflejar esa diferencia y el momento de medicion, sin demostrar por si sola
una ausencia de sobreajuste. Batch Normalization tambien distingue su
comportamiento entre entrenamiento y evaluacion.

### 5.3 Perdida predictiva y penalizacion L2

La perdida de Keras puede sumar a la crossentropy las penalizaciones L2 de los
pesos. Por eso el `val_loss` total de una configuracion con L2 no es
intercambiable con el de otra sin esa penalizacion. Para comparar modelos se
calcula tambien crossentropy predictiva sobre las mismas imagenes de
validacion, con los pesos restaurados y sin sumar regularizacion. La
penalizacion y la perdida total se conservan como evidencia separada.

Los callbacks monitorizan `val_predictive_loss`: Early Stopping tiene
paciencia 4 y restaura los mejores pesos; ReduceLROnPlateau tiene paciencia 2
y divide la tasa por dos. Ambos mantienen la misma definicion predictiva en
todas las configuraciones. No se equipara una diferencia de penalizacion con
una diferencia de calidad predictiva.

## 6. Optimizacion controlada e hiperparametros

### 6.1 Diseno y matriz experimental

El bloque de Jenaro se limita a entrenamiento y validacion. La evaluacion del
test oficial corresponde al bloque posterior de Jason, una vez congeladas
las configuraciones. Se conservan el split estratificado con semilla 42, la
normalizacion, las 24 clases, el formato de cada arquitectura, batch 128,
Adam y un presupuesto maximo de 20 epocas. El learning rate inicial es 0,001,
salvo en el experimento que cambia expresamente ese valor. Se fijan tambien
semillas de inicializacion por capa dentro de cada familia y se ejecutan las
corridas en el mismo entorno de CPU, con cuatro hilos intraoperacion y uno
interoperacion.

| ID | Arquitectura | Cambio respecto de su referencia |
| --- | --- | --- |
| MLP-0 | MLP | Referencia reentrenada sin Dropout, L2 ni Batch Normalization. |
| MLP-1 | MLP | Dropout 0,25. |
| MLP-2 | MLP | L2 0,0001. |
| MLP-3 | MLP | Batch Normalization activada. |
| CNN-0 | CNN | Referencia reentrenada con regularizacion base de EP2. |
| CNN-1 | CNN | Politica de Data Augmentation activada. |
| CNN-2 | CNN | Batch Normalization activada. |
| CNN-3 | CNN | L2 0,0001. |
| CNN-4 | CNN | Learning rate inicial 0,0005. |

Es una busqueda controlada de nueve configuraciones, no una exploracion de
todas las combinaciones posibles. Mantener un factor de cambio permite
interpretar cada diferencia respecto de su referencia. No identifica
interacciones entre tecnicas ni demuestra que el mejor candidato encontrado
sea un optimo global.

### 6.2 Resultados de las nueve configuraciones

Las nueve corridas EP3 estan completas. La fuente es
[resultados_experimentos.csv](reports/ep3/resultados_experimentos.csv), con
configuracion, metricas de validacion, tiempos, hashes y deltas respecto de
cada referencia. Las cifras se obtuvieron despues de guardar y recargar los
checkpoints. No son resultados de test ni metricas historicas reutilizadas.

| ID | F1 macro val | CE predictiva val | Penalizacion L2 | Perdida total val |
| --- | ---: | ---: | ---: | ---: |
| MLP-0 | 1,000000 | 0,003712040 | 0,000000000 | 0,003712040 |
| MLP-1 | 0,964444 | 0,130865589 | 0,000000000 | 0,130865589 |
| MLP-2 | 1,000000 | 0,005669938 | 0,067032710 | 0,072702631 |
| MLP-3 | 1,000000 | 0,000100632 | 0,000000000 | 0,000100632 |
| CNN-0 | 1,000000 | 0,000047780 | 0,000000000 | 0,000047780 |
| CNN-1 | 0,999620 | 0,002788004 | 0,000000000 | 0,002788004 |
| CNN-2 | 1,000000 | 0,000014559 | 0,000000000 | 0,000014559 |
| CNN-3 | 1,000000 | 0,000163709 | 0,061837122 | 0,062000830 |
| CNN-4 | 1,000000 | 0,000501503 | 0,000000000 | 0,000501503 |

| ID | Epocas / mejor epoca | Parametros totales | Entrenables | Tiempo fit | Curva |
| --- | ---: | ---: | ---: | ---: | --- |
| MLP-0 | 20 / 20 | 569.240 | 569.240 | 35,23 s | [Ver](images/ep3/curvas_MLP-0.png) |
| MLP-1 | 20 / 19 | 569.240 | 569.240 | 43,08 s | [Ver](images/ep3/curvas_MLP-1.png) |
| MLP-2 | 20 / 20 | 569.240 | 569.240 | 41,90 s | [Ver](images/ep3/curvas_MLP-2.png) |
| MLP-3 | 20 / 20 | 572.824 | 571.032 | 45,18 s | [Ver](images/ep3/curvas_MLP-3.png) |
| CNN-0 | 20 / 20 | 243.352 | 243.352 | 218,77 s | [Ver](images/ep3/curvas_CNN-0.png) |
| CNN-1 | 20 / 18 | 243.352 | 243.352 | 238,36 s | [Ver](images/ep3/curvas_CNN-1.png) |
| CNN-2 | 20 / 18 | 244.248 | 243.800 | 325,07 s | [Ver](images/ep3/curvas_CNN-2.png) |
| CNN-3 | 20 / 20 | 243.352 | 243.352 | 216,01 s | [Ver](images/ep3/curvas_CNN-3.png) |
| CNN-4 | 20 / 20 | 243.352 | 243.352 | 228,13 s | [Ver](images/ep3/curvas_CNN-4.png) |

Todos los modelos completaron las 20 epocas; no hubo parada anticipada.
EarlyStopping si restauro los mejores pesos. La columna de mejor epoca indica
ese checkpoint, contado desde uno, y puede diferir de la ultima epoca. El
tiempo mide `fit`, no el proceso completo de exportacion y auditoria. Los
parametros totales incluyen las estadisticas no entrenables de Batch
Normalization; no equivalen a todos los pesos entrenables ni incluyen el
estado de Adam.

Las condiciones y versiones quedan registradas en
[reproducibilidad.json](reports/ep3/reproducibilidad.json). Los historiales
individuales estan en `reports/ep3/histories/` y las curvas se enlazan en la
tabla. La serie train es el promedio de lotes durante el ajuste, con pesos
cambiantes y las perturbaciones activas; validacion se mide al final de la
epoca en modo inferencia. Esa diferencia impide interpretar automaticamente
la separacion entre curvas como sobreajuste.

### 6.3 Seleccion congelada antes de test

La seleccion tiene dos niveles. Dentro de cada corrida se conserva el
checkpoint con menor `val_predictive_loss`. Entre los candidatos de una misma
arquitectura se ordena por F1 macro de validacion descendente, perdida
predictiva ascendente, numero de parametros totales ascendente e identificador.
Las metricas se vuelven a calcular sobre el checkpoint restaurado; no se usa
el maximo de accuracy de toda la curva como si describiera esos pesos.

El manifiesto [seleccion_modelos.json](reports/ep3/seleccion_modelos.json)
registra `status: complete`, nueve configuraciones, `test_opened: false` y
`frozen_before_test: true`, junto con las configuraciones y hashes de los dos
modelos entregados a Jason.

| Arquitectura | Candidata | F1 macro val | CE predictiva val | Mejor epoca | Archivo |
| --- | --- | ---: | ---: | ---: | --- |
| MLP | MLP-3, Batch Normalization | 1,000000 | 0,000100632 | 20 | [MLP seleccionada](models/ep3/mlp_selected.keras) |
| CNN | CNN-2, Batch Normalization | 1,000000 | 0,000014559 | 18 | [CNN seleccionada](models/ep3/cnn_selected.keras) |

En MLP, la referencia, L2 y BN empatan en F1 macro 1,0. BN reduce la CE
predictiva de 0,003712040 a 0,000100632. Sus curvas alcanzan por primera vez
accuracy de validacion 1,0 en la epoca 2, frente a la 12 de la referencia y la
18 de L2. Esto muestra convergencia mas temprana en epocas; no una reduccion
del tiempo total de fit, que pasa de 35,23 a 45,18 segundos. Los parametros
totales aumentan de 569.240 a 572.824, de los cuales 571.032 son entrenables.

En CNN, BN tambien empata en F1 macro 1,0 con su referencia, pero reduce CE
predictiva de 0,000047780 a 0,000014559. El costo sube de 218,77 a 325,07
segundos y de 243.352 a 244.248 parametros totales, de los cuales 243.800 son
entrenables. La mejora de la metrica de desempate no se presenta como una
mejora de accuracy ni como una ventaja sin costo.

### 6.4 Efectos negativos y limites de la seleccion

MLP-1 con Dropout 0,25 obtiene F1 macro 0,964444: -3,56 puntos porcentuales
respecto de la referencia. Su mejor checkpoint es la epoca 19. Las curvas no
permiten atribuir el resultado a una causa unica ni descartar que otro
presupuesto de entrenamiento cambie el desenlace. El resultado se conserva y
no se selecciona en este protocolo.

CNN-1 con augmentation obtiene F1 0,999620 en el checkpoint de la epoca 18.
Alguna epoca de su curva alcanza accuracy de validacion 100%, pero el
checkpoint se fijo por menor CE predictiva. La fila final informa las
metricas de esos pesos, sin contradiccion con el maximo de la curva. La
politica no supera la referencia en el criterio declarado sobre este split y
presupuesto; no se concluye que todo aumento de datos perjudique el modelo.

L2 conserva F1 1,0 en ambas familias, pero no mejora su CE predictiva. En
MLP-2, la perdida total 0,072702631 se compone de CE 0,005669938 y
penalizacion 0,067032710. En CNN-3, la perdida total 0,062000830 se compone de
CE 0,000163709 y penalizacion 0,061837122. Interpretar toda la perdida total
como error predictivo exageraria la diferencia entre modelos. CNN-4, con
learning rate 0,0005, tampoco mejora a la referencia: conserva F1 1,0 con CE
0,000501503.

Siete de las nueve configuraciones empatan en F1 macro 1,0. Esa saturacion
limita lo que accuracy y F1 permiten distinguir y hace efectivo el desempate
por CE. Una perdida menor ordena estas corridas de validacion; no demuestra
por si sola mejor generalizacion externa, calibracion fuera del dataset ni
significancia estadistica. Se utilizo una unica semilla y un conjunto acotado
de cambios, sin estimar dispersion ni explorar todas sus combinaciones.

Los dos checkpoints y sus metadatos quedan congelados para la evaluacion,
auditoria y XAI de Jason. Este bloque no abre el CSV de test ni presenta
metricas nuevas de test. El [handoff de Jenaro](reports/ep3/jenaro_entrega.md)
detalla la carga, el orden de clases y las precauciones para interpretar los
artefactos.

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

Los bloques de Gonzalo y Jenaro estan versionados. Jason debe usar las
configuraciones congeladas en `reports/ep3/seleccion_modelos.json` y considerar
los cambios de distribucion por clase al interpretar las metricas finales.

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
