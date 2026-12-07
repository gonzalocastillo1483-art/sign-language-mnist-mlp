# Jason: entrega EP3 y examen transversal

## Qué quedó hecho

Tu bloque evalúa los dos modelos congelados, compara sus resultados, audita
errores y XAI y demuestra una predicción sobre una imagen.

- CNN-2: **98,84 % de accuracy, F1 macro 0,989336, 7.089 aciertos y 83 errores**.
- MLP-3: **81,30 %, F1 macro 0,793959, 5.831 aciertos y 1.341 errores**.
- Modelo recomendado: **CNN-2**, con mejor F1 y generalización observada;
  entrena más lento que MLP y todavía necesita validación externa.

## Abrir primero

1. `INFORME_TECNICO_EP3.md`: secciones 7 a 9 y cierre actualizado.
2. `presentation/GUION_JASON_EP3.md`: tus 3 minutos 20 segundos y preguntas.
3. `notebooks/04_sign_language_mnist_ep3_pipeline.ipynb`: notebook completo,
   con salidas de sus 14 celdas de código, auditoría y demo.
4. `reports/ep3/cobertura_rubricas.md`: cruce de todos los criterios de ambas pautas.

## Ejecutar en tu computador

Desde la carpeta del proyecto:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-ep3.txt
.venv\Scripts\python.exe scripts/evaluar_ep3.py
.venv\Scripts\python.exe scripts/demo_ep3.py
```

Abrir http://127.0.0.1:8765. Pulsar **Acierto: G**, luego **Error: G como H**.
Puedes cambiar el índice o cargar un PNG/JPG. El score no es una garantía
de acierto. Ctrl+C en la consola cierra el servidor.

El notebook contiene la misma demo sin necesitar el servidor. Para Colab,
abrir [el notebook desde GitHub en Colab](https://colab.research.google.com/github/gonzalocastillo1483-art/sign-language-mnist-mlp/blob/ep3-optimizacion/notebooks/04_sign_language_mnist_ep3_pipeline.ipynb) y ejecutar desde la primera
celda: descarga la rama pública y prepara el proyecto. La comprobación remota
terminó correctamente: 14 celdas, cero errores y demo con un acierto y un error.
La evidencia está en `output/ep3/04_pipeline_ejecutado_colab.ipynb` y
`reports/ep3/verificacion_colab.json`, separada de la ejecución local original.

## Integrar con el grupo

Esta carpeta es una copia de `ep3-optimizacion`, base `29ad3fb`. Los modelos
y la selección de Jenaro se conservaron intactos. El trabajo nuevo está
publicado en la misma rama, en el commit `085d56a`; el registro
`reports/ep3/publicacion.json` identifica la versión compartida verificada.

Para recibir la versión compartida, desde la copia habitual del equipo:

```powershell
git switch ep3-optimizacion
git pull --ff-only origin ep3-optimizacion
```

Revisar el informe, notebook, guion y presentación antes del ensayo.
`reports/ep3/trazabilidad_entrega.json` enumera archivos y huellas.
No reemplazar los archivos compartidos si un compañero los editó después
de la rama base: combinar sus aportes con este bloque.

La presentación grupal de diez diapositivas ya está en
`presentation/archivos/Presentacion_Grupal_EP3_EFT_Integrada.pptx`.
Las 1–3 se reconstruyeron del contenido de `base_ep3.md`; las 4–6 conservan
el contenido, las curvas y los libros de datos originales de Jenaro; las
7–10 corresponden al cierre de Jason. El grupo debe revisar y ensayar los
diez minutos. Colab ya se comprobó con todas las celdas sin errores.
Usar `presentation/ENSAYO_GRUPAL_EP3_EFT.md` para los turnos y preguntas.
Los tres deben poder responder sobre el flujo completo.

## Volver a generar evidencia

```powershell
python scripts/evaluar_ep3.py
python scripts/auditar_xai_ep3.py
python -m unittest discover -s tests -v
```

El evaluador verifica y reutiliza predicciones del mismo test/modelos.
Recalcular XAI no vuelve a entrenar. El manifiesto original de selección
sigue registrando el estado anterior a test; el estado posterior está en
`evaluacion_final.json`. Los resultados 98,03 % de EP2 son históricos.
