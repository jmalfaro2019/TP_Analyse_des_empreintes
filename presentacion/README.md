# Presentación · fase 1

Deck HTML estático (sin dependencias de red ni build). Abrir `index.html` en el navegador.

## Teclas

| Tecla | Acción |
|---|---|
| `←` `→` (o espacio) | Navegar |
| `F` | Pantalla completa |
| `S` | **Modo presentador**: diapositiva actual, siguiente, guion y cronómetro |
| `N` | Guion rápido (panel inferior) |
| `O` | Vista general de diapositivas |
| `T` | Ciclar tema (`academic-paper`, `editorial-serif`, `swiss-grid`, `minimal-white`, `corporate-clean`) |
| `#/N` en la URL | Ir directo a la diapositiva N |

Para exportar a PDF: `F` y luego imprimir (`Ctrl+P`) — cada diapositiva sale en una página.

## Contenido

12 diapositivas: portada · agenda · datos · pipeline (segmentación y 200 puntos) · LOSO ·
cuatro modelos · la imagen de la suela · resultados globales · hallazgo 1 (saltos) ·
hallazgo 2 (híbrida vs 1D) · conclusiones y limitaciones · preguntas.

Cada diapositiva tiene un **guion** en `<div class="notes">` (tecla `S`).
Las gráficas son CSS/SVG embebidos: no necesitan las imágenes DVC de `graficos/`.

## Cifras

Salen de los notebooks ejecutados en el servidor (`Entrenamiento.ipynb`, `Entrenamiento_CNN.ipynb`,
`Entrenamiento_CNN2D.ipynb`, `Entrenamiento_CNN2D_Hibrido.ipynb`):

| Modelo | Accuracy LOSO | σ por fold |
|---|---|---|
| MLP | 0,598 | — |
| CNN 2D pura | 0,653 | 0,072 |
| CNN 1D | 0,716 | 0,058 |
| CNN 2D híbrida | 0,717 | 0,051 |

Duraciones de prueba: `salidas/events.csv` (media 4,54 s; mediana 4,40 s; p95 6,94 s).

## Editar

Todo el texto vive en `index.html`. Para cambiar de idioma, se traducen los `<h1>/<h2>/<p>` y los
`<div class="notes">`. Para reorganizar diapositivas, mover los bloques `<section class="slide">`.
