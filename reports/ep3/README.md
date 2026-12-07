# Evidencias EP3

Esta carpeta concentra las evidencias nuevas de optimizacion y auditoria. Los
archivos historicos de EP1 y EP2 no deben sobrescribirse.

## Archivos esperados

- `plan_experimentos.csv`: factores comparados, condiciones comunes y responsable.
- `resultados_experimentos.csv`: metricas de entrenamiento y validacion de
  todas las configuraciones.
- `histories/`: historial por epoca para las nueve configuraciones.
- `seleccion_modelos.json`: criterio y configuracion elegida antes del test.
- `metricas_test_final.csv`: evaluacion unica de MLP y CNN seleccionadas.
- `metricas_por_clase.csv`: precision, recall, F1 y soporte por letra.
- `auditoria_sesgos.md`: alcance, sesgos observables, limitaciones y medidas.
- `reproducibilidad.json`: semillas, versiones, hashes y entorno.

Las curvas de cada corrida estan en `images/ep3/`. El directorio `models/ep3/`
contiene los dos modelos elegidos y ya evaluados por Jason. `seleccion_modelos.json`
registra las huellas de esos archivos para identificar los pesos exactos.

## Reglas de evidencia

1. Seleccionar hiperparametros con validacion, nunca con el test.
2. Cambiar un hiperparametro a la vez respecto de la linea base.
3. Registrar tambien experimentos con peores resultados.
4. Mantener la misma particion, semilla y presupuesto cuando se comparen
   configuraciones.
5. No afirmar equidad demografica: Sign Language MNIST no entrega atributos
   suficientes para medirla.
6. Identificar claramente resultados historicos y resultados nuevos de EP3.

## Cierre de Jason

`evaluacion_final.json` registra la evaluación posterior a la selección,
y `predicciones_finales.npz` conserva sus scores y etiquetas verificables.
`clasificacion_*.txt`, `matriz_*.csv` y `predicciones_*.csv` permiten inspección.
`protocolo_xai.json` y `casos_xai.csv` documentan Grad-CAM y LIME.
`modelo_recomendado.json` identifica CNN-2; `casos_demo.json` declara los
aciertos/errores elegidos para mostrar el prototipo.
`trazabilidad_entrega.json` registra los cambios locales de Jason.
