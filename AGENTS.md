# AGENTS.md — Contexto del proyecto

## Qué es esto

TP «Analyse des empreintes» (IMT — IA et santé): clasificación de actividades a partir de plantillas de presión (insoles HUMAPS). Dataset: 32 sujetos × 31 actividades × ~10 repeticiones cada una.

Pipeline: datos crudos (HUMAPS) → notebooks → datasets en `salidas/` → (próximo) red neuronal de clasificación de actividad.

Flujo de trabajo: el código se escribe y valida en local (Windows), se hace `git push`, y se ejecuta en el servidor. **Nunca correr el pipeline completo en local** (el archivo grande no está aquí).

## Estructura del repo

```
notebooks/          ← todo el código (en git)
  Telechargement.ipynb   ← crudos → salidas/presion.csv + events.csv + presion_con_eventos.csv
  Exploracion.ipynb      ← EDA; aquí se descubrieron las ~10 pruebas por actividad
  Promediado.ipynb       ← dataset promediado por sujeto-actividad
salidas/            ← datasets generados (DVC: salidas.dvc en la raíz, no en git)
graficos/           ← gráficas de verificación (DVC: graficos.dvc en la raíz)
HUMAPS_donnees/     ← crudos locales (Pressure/insoles.csv, Events/classif.csv por Sujet/Sequence)
salidas.dvc /
graficos.dvc        ← punteros DVC en la raíz; remote `mydrive` (gdrive) como default en .dvc/config
docs/               ← PDFs del curso (no versionados)
```

## Entornos (importante)

- **Servidor** (donde corre todo): repo en `/home/fise/workdir/jalfaro/TP1/TP_Analyse_des_empreintes`; crudos en `/home/fise/HUMAPS`. Los notebooks hacen `os.chdir(...)` a ese path. pandas 2.x.
- **Local** (Windows): Python 3.14 + pandas 3.x, más estricto (no permite asignar floats a columnas de texto). `salidas/presion_con_eventos.csv` NO existe aquí, solo en el servidor. Validar lógica con pruebas sintéticas.

## Los datos (lo esencial)

- 32 sujetos (S01–S32), 31 actividades (`Standing in T-pose` incluida), ~10 secuencias por sujeto (S13 tiene 9) = 319 secuencias.
- **Secuencia** = bloque de grabación (~150 s) donde el sujeto hace TODAS las actividades una vez. ¡No es una actividad!
- Cada actividad se repite ~10 veces por sujeto: una por secuencia. Cada secuencia trae su propio reloj (Time 0→~150 s, ~100 Hz).
- **«Prueba»** = una ejecución de una actividad por un sujeto. Detección: en orden de grabación, dentro de cada par (Sujet, Name), se abre nueva prueba cuando el reloj retrocede (`Time.diff() < 0`, cambio de secuencia) o salta > 0.1 s hacia adelante (siguiente ejecución; también separa ocurrencias dobles dentro de una secuencia, p. ej. T-pose, 2 por secuencia).
- Columnas de `presion*.csv` (53): `Sujet;Secuencia;Time` + 50 canales (left/right: 16 presiones [N/cm²], aceleración XYZ [g], angular XYZ [dps], fuerza total [N], COP X/Y).
- `events.csv`: `Sujet;Secuencia;Name;Class;Frame Start;Timestamp Start;Frame End;Timestamp End`.
- El `events.csv` tiene irregularidades (secuencias con <31 actividades, T-pose con 2 eventos por secuencia, actividades duplicadas o faltantes); por eso la distribución real no es rectangular: 10,203 pruebas en total — 802 combos con 10, 31 con 20 (T-pose), 71 con 9 (S13 y faltantes), unos pocos con más.
- **Todos los CSV del proyecto van con `sep=";"`.**

## Corrección clave (dic 2026, commit 09ee239)

El etiquetado de `presion_con_eventos.csv` en `Telechargement.ipynb` enmascaraba solo por tiempo → filas de todos los sujetos quedaban etiquetadas por el último evento que cubriera ese rango (contaminación entre sujetos en los bordes). Corregido: el etiquetado se hace secuencia por secuencia (`Sujet` + `Secuencia`), asignando cada fila al evento de su ventana `[inicio, fin)` con `np.searchsorted` (rápido: minutos, no horas). Tras tocar esa celda hay que REGENERAR `presion_con_eventos.csv` en el servidor antes de usarlo aguas abajo.

## Notebooks: qué hace cada uno

- `Telechargement.ipynb`: crudos → `presion.csv` (1.37 GB), `events.csv` y el merge etiquetado `presion_con_eventos.csv`. La celda del merge etiqueta secuencia por secuencia con `searchsorted` (minutos).
- `Exploracion.ipynb`: EDA; gráficas por sujeto/actividad; descubrió la estructura de ~10 pruebas (celdas 15–20).
- `Promediado.ipynb`: sobre `presion_con_eventos.csv` → remuestrea cada prueba a 200 puntos en tiempo relativo 0→1 → promedio y std por (Sujet, Name, t_norm) → `presion_promediado.csv`, `presion_promediado_std.csv`, `presion_promediado_meta.csv` + gráficas en `graficos/`.
- `Entrenamiento.ipynb` (fase 1, variante A): MLP en PyTorch (10,000 features → 256 → 128 → 31) con **LOSO estricto** (32 folds; train 31 sujetos, test 1, 3 sujetos de train como val para early stopping). Estandarización por feature con stats solo de train. Salidas: `salidas/entrenamiento_predicciones_loso.csv`, `entrenamiento_loso_metricas.csv`, `entrenamiento_loso_confusion.npy` + `graficos/entrenamiento_loso_confusion.png`. Validado local con datos sintéticos; se ejecuta en el servidor.
- `Entrenamiento_CNN.ipynb` (fase 1, variante A): mismo protocolo LOSO y mismas seeds que el MLP — solo cambia el modelo: CNN 1D (3 bloques Conv1d(64→128→256, k=5)+BN+ReLU+MaxPool → FC 31) sobre (50 canales × 200 puntos). Salidas `salidas/entrenamiento_cnn_*` + `graficos/entrenamiento_cnn_loso_confusion.png`; celda final de comparación MLP vs CNN → `salidas/entrenamiento_comparacion_mlp_cnn.csv`.
- `Entrenamiento_CNN2D.ipynb` (fase 1, variante A): mismo protocolo LOSO y mismas seeds que MLP/CNN 1D — la prueba se presenta como **imagen de la suela**: las 16 presiones de cada pie → rejilla 15×7 (IDW p=2; posiciones canónicas S1–S16 según Gautier et al. 2026 Tabla 1, numeración espejo ⇒ misma posición anatómica en ambos pies) → imagen (7 canales × 30 alto × 200 tiempo), pie izq. arriba y der. abajo. CNN 2D (3 bloques Conv2d(64→128→256, k=5×5)+BN+ReLU+MaxPool → FC 31). Salidas `salidas/entrenamiento_cnn2d_*`, `graficos/entrenamiento_cnn2d_loso_confusion.png`, gráfica de verificación del mapa `graficos/cnn2d_mapa_verificacion.png` (rollover en Walking + baricentro ↔ COP X grabado) y comparación a 3 modelos → `salidas/entrenamiento_comparacion_mlp_cnn_cnn2d.csv`. Validado local con datos sintéticos; se ejecuta en el servidor.
- `Entrenamiento_CNN2D_Hibrido.ipynb` (fase 1, variante A): mismo protocolo LOSO y mismas seeds que los anteriores. Rama imagen idéntica al CNN 2D (32 presiones) + rama Conv1d sobre los 18 canales que la imagen no ve (aceleración, giro, fuerza y COP de cada pie) → concatenadas antes de la FC 31. Restaura la paridad de información con el CNN 1D: la única diferencia es la representación espacial. Salidas `salidas/entrenamiento_cnn2dhib_*`, `graficos/entrenamiento_cnn2dhib_loso_confusion.png` y comparación a 4 modelos → `salidas/entrenamiento_comparacion_4modelos.csv`.

## Próximo paso planificado (fase 2)

Comparación A) todas las pruebas (hecha: `Entrenamiento.ipynb` MLP, `Entrenamiento_CNN.ipynb` CNN 1D, `Entrenamiento_CNN2D.ipynb` CNN 2D y `Entrenamiento_CNN2D_Hibrido.ipynb` híbrida) vs B) dataset promediado vs C) 1 prueba aleatoria por combo (control de tamaño). Decidir tras ver el rendimiento de A. Test siempre con pruebas individuales de sujetos no vistos (regla LOSO del profesor).

## Reglas de trabajo (preferencias del dueño)

- Código mínimo: solo lo necesario, una celda por paso, sin verborrea.
- Comentarios cortos: qué se hace y por qué.
- Narrar TODO lo que se hace; preguntar antes de cavar en los datos.
- Salidas grandes → `salidas/` (DVC); gráficas → `graficos/` (DVC).

## Trampas conocidas

1. `presion_con_eventos.csv` solo existe en el servidor: no intentar correr `Promediado.ipynb` en local.
2. pandas 3.x (local) rompe la celda del merge por el dtype de texto (`presion["Class"] = ""` + asignación de floats); en el servidor (pandas 2.x) funciona tal cual.
3. Nombres de actividades con espacios finales ("Balancing on the right leg "): no normalizarlos sin avisar, rompe la correspondencia con lo ya generado.
4. El remuestreo de Promediado alinea solo inicio/fin de la prueba, no fases internas: en actividades cíclicas el promedio difumina los pasos (conocido y aceptado por diseño).
5. En la CNN, al pasar de (N, tiempo, canales) a (N, canales, tiempo), `astype("float32")` usa `order="K"` por defecto y deja el layout transpuesto (no contiguo) → Conv1d quiere contiguo: usar `astype("float32", order="C")`.
6. En la CNN 2D, `X_img` ocupa ~1.7 GB (10,203 × 7 × 30 × 200 float32) y el tensor de train por fold ~1.6 GB: vigilar RAM/VRAM en el servidor. Las posiciones de sensores son canónicas (normalizadas, no mm reales: la talla de suela varía por sujeto) y los píxeles entre sensores son interpolación IDW, no dato medido.
7. Los canales de COP se llaman "center of **pressure** X/Y": para separar presiones de señales usar `c.startswith(("left pressure", "right pressure"))`, nunca `"pressure" in c` (el COP quedaría fuera sin aviso).
