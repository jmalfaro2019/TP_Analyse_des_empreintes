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
presentacion/       ← deck HTML de la fase 1 (index.html, offline, guion en modo presentador) + README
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

- `Telechargement.ipynb`: crudos → `salidas/presion.csv` (1.37 GB), `events.csv` y el merge etiquetado `presion_con_eventos.csv`. La celda del merge etiqueta secuencia por secuencia con `searchsorted` (minutos). **TP2**: además lee `Measures/` → `salidas/mesures.csv` (cm→m, `gender_male` y las variables derivadas A2: `leg_rel`, `thigh_shank_l/r`, `foot_rel_l/r`, `heel_foot_l/r`, `asimetria_pies`).
- `Exploracion.ipynb`: EDA; gráficas por sujeto/actividad; descubrió la estructura de ~10 pruebas (celdas 15–20).
- `ExploracionMedidas.ipynb` (TP2): EDA de los 32 perfiles antropométricos (calidad, variabilidad, correlaciones, ratios del enunciado, asimetría G/D) → `graficos/tp2_medidas_*.png`.
- `Promediado.ipynb`: sobre `presion_con_eventos.csv` → remuestrea cada prueba a 200 puntos en tiempo relativo 0→1 → promedio y std por (Sujet, Name, t_norm) → `presion_promediado.csv`, `presion_promediado_std.csv`, `presion_promediado_meta.csv` + gráficas en `graficos/`.
- `Entrenamiento.ipynb` (fase 1, variante A): MLP en PyTorch (10,000 features → 256 → 128 → 31) con **LOSO estricto** (32 folds; train 31 sujetos, test 1, 3 sujetos de train como val para early stopping). Estandarización por feature con stats solo de train. Salidas: `salidas/entrenamiento_predicciones_loso.csv`, `entrenamiento_loso_metricas.csv`, `entrenamiento_loso_confusion.npy` + `graficos/entrenamiento_loso_confusion.png`. Validado local con datos sintéticos; se ejecuta en el servidor.
- `Entrenamiento_CNN.ipynb` (fase 1, variante A): mismo protocolo LOSO y mismas seeds que el MLP — solo cambia el modelo: CNN 1D (3 bloques Conv1d(64→128→256, k=5)+BN+ReLU+MaxPool → FC 31) sobre (50 canales × 200 puntos). Salidas `salidas/entrenamiento_cnn_*` + `graficos/entrenamiento_cnn_loso_confusion.png`; celda final de comparación MLP vs CNN → `salidas/entrenamiento_comparacion_mlp_cnn.csv`.
- `Entrenamiento_CNN2D.ipynb` (fase 1, variante A): mismo protocolo LOSO y mismas seeds que MLP/CNN 1D — la prueba se presenta como **imagen de la suela**: las 16 presiones de cada pie → rejilla 15×7 (IDW p=2; posiciones canónicas S1–S16 según Gautier et al. 2026 Tabla 1, numeración espejo ⇒ misma posición anatómica en ambos pies) → imagen (7 canales × 30 alto × 200 tiempo), pie izq. arriba y der. abajo. CNN 2D (3 bloques Conv2d(64→128→256, k=5×5)+BN+ReLU+MaxPool → FC 31). Salidas `salidas/entrenamiento_cnn2d_*`, `graficos/entrenamiento_cnn2d_loso_confusion.png`, gráfica de verificación del mapa `graficos/cnn2d_mapa_verificacion.png` (rollover en Walking + baricentro ↔ COP X grabado) y comparación a 3 modelos → `salidas/entrenamiento_comparacion_mlp_cnn_cnn2d.csv`. Validado local con datos sintéticos; se ejecuta en el servidor.
- `Entrenamiento_CNN2D_Hibrido.ipynb` (fase 1, variante A): mismo protocolo LOSO y mismas seeds que los anteriores. Rama imagen idéntica al CNN 2D (32 presiones) + rama Conv1d sobre los 18 canales que la imagen no ve (aceleración, giro, fuerza y COP de cada pie) → concatenadas antes de la FC 31. Restaura la paridad de información con el CNN 1D: la única diferencia es la representación espacial. Salidas `salidas/entrenamiento_cnn2dhib_*`, `graficos/entrenamiento_cnn2dhib_loso_confusion.png` y comparación a 4 modelos → `salidas/entrenamiento_comparacion_4modelos.csv`.

## TP2 (biomécanique) — `docs/TP_2.md`

Protocolo y código común en `notebooks/tp2_comunes.py` (módulo, no notebook): carga y segmentación
de pruebas, remuestreo, `con_pooling` (M3), `con_fisica` (M4), `ctargets_bio` (M5), pérdidas de
M5/M6, el modelo `EncoderCNN`+`Red`/`RedBio` y `correr_loso` (LOSO + estandarización solo-train).
Los notebooks lo importan con `sys.path.append("notebooks")`.

- `TP2_Base.ipynb`: señales → 30 clases (T-pose fuera), 200 puntos, duración real, A/A2, chequeo de
  unidades y del umbral de contacto, verificación de las regiones G/D → `salidas/tp2_dataset.npz`
  + `tp2_dataset_meta.csv`. Los demás notebooks cargan eso con `tp2.cargar_dataset()`.
- `TP2_M0_M1_M2.ipynb`: M0 (IPS), M1 (+A), M2 (+A2) y controles (solo A; solo edad+género).
- `TP2_M3_M4.ipynb`: M3 (pooling 58), M4 (8 canales físicos 58) y M4b (66) + figuras de regiones y
  de fuerzas antes/después de /mg + escala temporal t0.
- `TP2_M5_M6.ipynb`: supervisión auxiliar (barrido λ) y penalidad de compatibilidad (barrido λ),
  con las firmas bio por clase y el error auxiliar.
- `TP2_Sintesis.ipynb`: M0–M7 sobre LOSO completo, tabla macro F1 + parámetros, recall por clase,
  diferencias aparcadas por sujeto, matriz de confusión del mejor → `salidas/tp2_bilan_*.csv`.
- `JOURNAL_TP2.md` (raíz): journal de decisiones y resultados (lo pide el enunciado). No va en
  `docs/` porque esa carpeta está en `.gitignore`.

Folds de desarrollo fijados de antemano: `tp2.FOLDS_DEV = ["S02","S06","S18","S30"]`; el bilan usa
los 32. Para una pasada rápida, `SUJETOS_TEST = tp2.FOLDS_DEV`; para el bilan, `None`.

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
8. `salidas/mesures.csv` (TP2) sale de `HUMAPS/Measures/`, que **solo está en el servidor** y no está en `HUMAPS_donnees/`. El layout real es `Measures/S01/mesures.txt` (un archivo por sujeto, **una fila**, id en la carpeta). La celda de Telechargement busca `.txt` y `.csv` y resuelve el sujeto por columna explícita → nombre de archivo → carpeta → último recurso 32 filas en orden S01→S32 (con aviso). Luego comprueba duplicados, cruza los sujetos con `salidas/events.csv` e imprime la tabla Sujet/masa/talla: **verificarla a ojo antes de entrenar**, porque un id mal asignado contaminaría M1/M2 y la normalización por peso de M4–M6 sin dar error. `ExploracionMedidas` y todos los `TP2_*` corren solo en el servidor tras generar ese CSV.
9. En TP2 la T-pose se excluye (30 clases, no 31): los nombres de clase y el índice `y` no coinciden con los de TP1. Para comparar con TP1 hay que excluirla también allí. Los nombres conservan sus espacios finales (trampa 3).
10. `salidas/tp2_dataset.npz` (~380 MB) es un derivado de `presion_con_eventos.csv`: si se regenera el CSV hay que volver a correr `TP2_Base.ipynb` antes que los notebooks M0–M7.
11. En M4 la fuerza ya está en N (calibrada por el peso, **no** dividida por él) y el COP ya viene en [-0,5; +0,5]: dividir otra vez por `mg` o por la longitud del pie es doble normalización. El umbral de contacto (`tp2.UMBRAL_CONTACTO = 0.02` en BW) está elegido a priori, no ajustado.
