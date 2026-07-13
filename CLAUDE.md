# CLAUDE.md — Proyecto Final de Lenguaje Natural (NLP)

Guía para trabajar en el **proyecto final** de la materia de Procesamiento de
Lenguaje Natural de la Maestría (UCB), con el profesor **Kenji** (`kenjikv`).

## Contexto del proyecto

- Es un proyecto **académico y didáctico** en **español**. El código debe ser
  claro y explicativo, no "de producción".
- La **consigna oficial** está en **[proyecto.md](./proyecto.md)**: un sistema de
  PLN de punta a punta (preprocesamiento → representación → LDA → sentimiento →
  clasificación clásico vs. neuronal) con **interfaz de uso** y demo en vivo.
  Leerla antes de empezar cualquier tarea.
- Todo el material de clase avanzado hasta ahora está resumido en
  **[avance.md](./avance.md)**.
- El material fuente vive en `Contexto/`: notebooks `Untitled*.ipynb`
  (incrementales) y capturas `WhatsApp Image *.jpeg` de otros notebooks del
  profesor.
- Entorno: **Python 3.14**, Jupyter. Librerías: `numpy`, `pandas`,
  `scikit-learn`, `gensim`, `nltk`, `spacy` (`es_core_news_sm`),
  `tensorflow`/`keras`, `unidecode`.

## Índice de documentos

- **[proyecto.md](./proyecto.md)** — **Consigna oficial** del proyecto final
  (transcripción exacta de `Proyecto_Final_PLN.pdf`): objetivo, requisitos
  obligatorios, los 12 casos de uso, la interfaz y la presentación final.
- **[avance.md](./avance.md)** — Resumen completo de todo lo avanzado en clase
  (temario, detalle por notebook, ejercicios, entorno y próximos pasos).

---

## Estilo de código del profesor (SEGUIR SIEMPRE)

El código que se genere para este proyecto debe **imitar el estilo de Kenji**.
Reglas observadas en su material:

### Idioma
- **Todo en español**: comentarios, strings, markdown, y **nombres de variables y
  funciones** (`oraciones`, `tokenizado`, `puntuar`, `muestrear`, `vectorizador`,
  `etiqueta`, `nuevo`, `filtrados`).
- Tono **didáctico y cercano**. Los comentarios explican el *porqué* pedagógico,
  no solo el *qué*.
- Los comentarios `#` suelen ir **sin tildes** (`informacion`, `numero`,
  `mas`, `analisis`); la prosa en celdas markdown **sí** lleva tildes.

### Comentarios
- **Comenta línea por línea** de forma explicativa. Cada línea relevante lleva su
  comentario que la describe en lenguaje natural.
- Comentarios inline alineados a la derecha para anotar datos:
  ```python
  [0.9, 0.0], # perro: muy animal, no vuela
  ```
- Comentarios de bloque numerados para narrar los pasos:
  `# 1) Vectorizar`, `# 2) Entrenar`, `# 3) Predecir`.
- **NO usa docstrings** (`"""..."""`). Todo se documenta con `#`.

### Estructura de notebooks
- Primera celda: `!pip install <libs> -q` y luego `print` de la versión
  (`print(" - gensim - ", gensim.__version__)`).
- Secciones markdown con **numeración jerárquica alfanumérica**: `# 0. Preparación
  del entorno`, `## Parte A`, `## A.1`, `## A.2`, `## A3.`, `# A.4`, `## B1.`.
  (El formato del punto es algo inconsistente — `A3.` y `A.3` conviven.)
- Corpus y ejemplos **de juguete, pequeños y temáticos** (animales, realeza,
  clima, capitales, reseñas).
- Algoritmos implementados **a mano en Python puro** cuando el objetivo es
  entender el concepto (forward del HMM, celda LSTM, forward de la RNN); librerías
  cuando el foco es aplicar (sklearn, gensim, keras).

### Ejercicios
- Patrón fijo: `🏋️ Ejercicio N — Título`, seguido de **"Consigna (en clase):"**
  en negrita y una lista numerada.
- La solución se deja como plantilla comentada: `# TODO 1:`, `# TODO 2:`.

### Naming y formato
- `snake_case`, nombres cortos y descriptivos en español.
- Variantes con sufijo: `modelo`/`modelo_b`, `vec`/`vec_bin`, `X`/`Xb`.
- **f-strings con especificadores de alineación** para salidas tabulares:
  ```python
  print(f" {w:12s} {s:.3f}")
  print(f"{etiqueta:9s} ({score:+d}) {texto}")
  ```
- `.round(2)` / `round(x, 3)` y `pd.DataFrame(..., index=..., columns=...)` para
  mostrar matrices legibles.

### Reproducibilidad
- **Semilla constante `42`** en todo: `seed=42`, `np.random.seed(42)`,
  `np.random.default_rng(42)`. En sklearn `random_state=0`.
- En `gensim.Word2Vec` fija `workers=1` para resultados reproducibles.

---

## Al trabajar en este repo

- Antes de escribir código, revisar `avance.md` y el notebook de `Contexto/`
  correspondiente al tema, para reutilizar sus estructuras y nombres.
- Escribir código nuevo **en el estilo de Kenji** (arriba). Si se duda entre dos
  formas, elegir la que se parezca al material existente.
- No introducir librerías nuevas sin necesidad; preferir las ya usadas en clase.
- Mantener el idioma español en todo el contenido dirigido a la entrega.
- Cuando se defina la **consigna oficial del proyecto final**, actualizar la
  sección 5 de `avance.md` con los requisitos reales.
