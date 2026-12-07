# Auditoría de sesgos observables y límites

La auditoría de datos de Gonzalo documenta un cambio de soporte por letra
entre train y test y ausencia de duplicados exactos. Esto no demuestra
independencia por persona ni elimina otras similitudes entre imágenes.

La evaluación final de Jason mide diferencias por letra. La peor clase
MLP es R (F1 0,325459); las más débiles CNN son G (0,942363),
H (0,954233) y T (0,955789). Las cuatro confusiones principales CNN
suman 79 de sus 83 errores: G/H, T/X, H/G y N/M.

El dataset carece de atributos demográficos suficientes. El desempeño por
letra no permite afirmar equidad entre grupos de personas. El alcance es
ASL estático: no representa todas las lenguas de señas y excluye J/Z.

Medidas concretas:

- Recoger datos externos consentidos y diversos y separar por persona,
  cámara y sesión para revisar generalización con menor dependencia.
- Evaluar G/H, T/X y N/M con soporte documentado y métricas por clase.
- Monitorear soporte y errores cuando cambie el dominio de captura.
- Calibrar scores y definir abstención en una validación separada, sin
  elegir umbrales según este test. Ocho errores CNN tienen score ≥0,9.
- Mantener supervisión y comunicar las clases y condiciones cubiertas.

El informe integrado, sección 7.4, relaciona cada hallazgo con la medida y
la evidencia futura requerida. Las propuestas están documentadas; no se
presentan como una auditoría externa o demográfica ya ejecutada.
