# Guion base EP3 - 10 minutos

El guion contiene una base oral. Debe actualizarse con los resultados reales
de Jenaro y Jason antes de ensayar la version final.

## Gonzalo Castillo - diapositivas 1 a 3 (00:00-03:15)

### Diapositiva 1 - 60 segundos

Buenas noches. Somos Gonzalo Castillo, Jenaro Marin y Jason Aguilera. En esta
tercera entrega presentamos la etapa final de nuestro proyecto de
clasificacion de imagenes de lenguaje de senas. El caso consiste en reconocer
24 letras estaticas de ASL a partir de imagenes de manos de 28 por 28 pixeles.
En vez de reconstruir la solucion, reutilizamos el Pipeline de las entregas
anteriores para optimizarlo, auditarlo y seleccionar tecnicamente entre una
MLP mejorada y una CNN final. Para decidir consideramos F1 macro, accuracy,
generalizacion, costo tecnico y explicabilidad.

### Diapositiva 2 - 70 segundos

Organizamos el trabajo como un Pipeline Integrado siguiendo CRISP-DM. Primero
definimos el problema y revisamos los datos. Luego mantenemos el mismo split,
la normalizacion y los formatos que necesita cada modelo. Sobre esa base
comparamos configuraciones de MLP y CNN con regularizacion y cambios
controlados de hiperparametros. La validacion se usa para escoger las mejores
configuraciones y el test queda reservado para la evaluacion final. Finalmente
auditamos errores, explicabilidad y limitaciones. Esta separacion es importante
porque evita escoger un modelo que se aprendio indirectamente el conjunto de
test y mantiene trazabilidad entre cada decision y su evidencia.

### Diapositiva 3 - 65 segundos

Trabajamos con Sign Language MNIST. El entrenamiento original contiene 27.455
imagenes y el test oficial 7.172. Del entrenamiento dejamos 21.964 ejemplos
para entrenar y 5.491 para validar, manteniendo la distribucion de las 24
clases. J y Z no aparecen porque sus senas requieren movimiento. No detectamos
duplicados exactos ni imagenes compartidas entre train y test. Sin embargo, la
proporcion por letra cambia hasta 3,46 puntos porcentuales: E aumenta y R
disminuye en test. Esto justifica usar F1 macro y metricas por clase. Ademas,
el dataset no trae atributos demograficos suficientes para afirmar equidad,
por lo que nuestro alcance se limita a imagenes estaticas similares a las del
dataset.

## Jenaro Marin - diapositivas 4 a 6 (03:20-06:35)

### Diapositiva 4 - 60 segundos

Partimos de las lineas base historicas de la MLP y la CNN. Probamos tecnicas de
regularizacion para reducir sobreajuste: Dropout, Early Stopping, Batch
Normalization, penalizacion L2 y aumento de datos cuando corresponde. Cada
tecnica se incluye por una razon concreta y se compara con su linea base.

### Diapositiva 5 - 65 segundos

La optimizacion se realizo de forma controlada: mismo split, misma semilla y
mismo criterio de evaluacion. Cambiamos un hiperparametro a la vez y registramos
tanto mejoras como resultados negativos. La seleccion se hizo con F1 macro de
validacion y perdida de validacion; no usamos test para elegir.

### Diapositiva 6 - 70 segundos

[Completar con las dos configuraciones realmente seleccionadas, sus curvas y
la justificacion de los hiperparametros. No memorizar cifras hasta que el CSV
de resultados este versionado y coincida con el informe.]

## Jason Aguilera - diapositivas 7 a 10 (06:40-10:00)

### Diapositiva 7 - 50 segundos

[Presentar las metricas reales de test de las configuraciones congeladas:
accuracy, precision, recall, F1 macro y brecha de generalizacion. Explicar por
que F1 macro ayuda a dar el mismo peso a cada clase.]

### Diapositiva 8 - 50 segundos

[Explicar las clases debiles, confusiones y ejemplos. Mostrar Grad-CAM como una
aproximacion a las regiones relacionadas con la decision, no como causalidad.
Incluir la tecnica XAI para MLP o declarar por que no fue viable.]

### Diapositiva 9 - 60 segundos

[Comparar MLP y CNN en calidad, generalizacion, costo y explicabilidad. Indicar
el modelo recomendado y justificarlo con mas de un criterio.]

### Diapositiva 10 - 40 segundos

En conclusion, el Pipeline permite comparar los modelos de manera trazable y
reproducible. La recomendacion final es [MODELO] porque [EVIDENCIA REAL]. Aun
asi, el resultado se limita a letras estaticas y a la distribucion de este
dataset. Como siguiente paso proponemos validarlo con imagenes externas mas
diversas y monitorear su desempeno antes de cualquier uso real.
