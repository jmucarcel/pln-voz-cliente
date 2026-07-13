# Avance del Proyecto — Lenguaje Natural (NLP)

> Maestría UCB — Materia: Procesamiento de Lenguaje Natural
> Profesor: **Kenji** (`kenjikv`)
> Estado a la fecha: **2026-07-13**

> **Consigna oficial del proyecto final:** ver **[proyecto.md](./proyecto.md)**
> (transcripción exacta de `Proyecto_Final_PLN.pdf`).

Este documento resume **todo lo que se avanzó en clase** (el material que dejó el
profesor en la carpeta `Contexto/`) para tenerlo como base del **proyecto final**.
El material son notebooks de Jupyter (`.ipynb`) y capturas de pantalla de otros
notebooks (imágenes de WhatsApp). Todo el código es didáctico, en **español**, con
ejemplos de juguete (animales, realeza, clima, reseñas de productos).

---

## 1. Temario cubierto

El curso va del **preprocesamiento de texto** hasta las **redes neuronales
recurrentes**, en este orden:

| # | Bloque | Tema | Herramienta principal |
|---|--------|------|----------------------|
| 1 | Preprocesamiento | Normalización (minúsculas, URLs, menciones, tildes, puntuación) | `re`, `unidecode` |
| 2 | Preprocesamiento | Tokenización | `nltk.word_tokenize` |
| 3 | Preprocesamiento | Stop Words | `nltk.corpus.stopwords` |
| 4 | Preprocesamiento | Stemming | `nltk.stem.snowball.SnowballStemmer` |
| 5 | Preprocesamiento | Lematización | `spacy` (`es_core_news_sm`) |
| 6 | Representación | Bag of Words (BoW) | `sklearn.CountVectorizer` |
| 7 | Representación | Similitud de coseno | `sklearn.metrics.pairwise.cosine_similarity` |
| 8 | Representación | TF-IDF | `sklearn.TfidfVectorizer` |
| 9 | Clasificación | Naive Bayes (spam) — Multinomial y Bernoulli | `sklearn.naive_bayes` |
| 10 | Clasificación | Naive Bayes de sentimientos | `MultinomialNB` |
| 11 | Modelos probabilísticos | HMM + Forward/Viterbi (a mano) | `numpy`, `pandas` (Python puro) |
| 12 | Embeddings | Word2Vec (one-hot → denso, analogías) | `gensim.Word2Vec` |
| 13 | Temas | LDA (Topic Modeling) | `sklearn.LatentDirichletAllocation` |
| 14 | Sentimiento | Análisis léxico (diccionario, negación, intensificadores, ironía) | Python puro |
| 15 | Deep Learning | RNN desde cero + RNN con Keras | `numpy`, `tensorflow.keras` |
| 16 | Deep Learning | LSTM y GRU (compuertas, forget gate) | `numpy`, `keras` |

---

## 2. Detalle por notebook (`Contexto/*.ipynb`)

Los 6 notebooks `Untitled*.ipynb` son **incrementales** (cada uno agrega una sección
sobre el anterior):

### `Untitled.ipynb` — Embeddings (Word2Vec)
- **Parte A – Embedding**: de one-hot disperso (`np.eye`) a vector denso.
  - `vocab = ["perro","gato","avion","helicoptero"]`, features `es_animal`/`vuela`.
  - Similitud de coseno para mostrar que perro≈gato y avion≈helicoptero.
- **A.2 Entrenar Word2Vec**: corpus de 20 oraciones (realeza, capitales, animales,
  deportes) `× 40`. `Word2Vec(vector_size=50, window=4, min_count=2, sg=1,
  epochs=60, seed=42, workers=1)`.
- **A.3 Similitudes**: `most_similar("rey")`, `most_similar("paris")`,
  `similarity("rey","reina")` vs `similarity("rey","perro")`.
- **A.4 Aritmética de palabras**: `rey - hombre + mujer = reina` con
  `most_similar(positive=["rey","mujer"], negative=["hombre"])`.

### `Untitled (1).ipynb` — Word2Vec + **LDA**
- Repite la Parte A y agrega **Topic Modeling con LDA**:
  - `STOP_ES` (stopwords en español hechas a mano con `.split()`).
  - Corpus de 12 documentos (deportes / política-economía / tecnología).
  - `CountVectorizer(stop_words=STOP_ES, min_df=1)` →
    `LatentDirichletAllocation(n_components=3, learning_method="batch", max_iter=50)`.
  - **B.3**: `temas_de(texto)` → distribución de temas y tema dominante (`argmax`).

### `Untitled (2).ipynb` — **Análisis de Sentimientos (léxico)**
- **Parte A – Enfoque léxico**: diccionario `LEX` (palabra → polaridad de -2 a +2).
  - `puntuar_simple(texto)`: normaliza, suma polaridad, etiqueta
    `POSITVO`/`NEGATIVO`/`NEUTRO`.
- **A.2 Negación e intensificadores**: `NEG` (no, jamas, nunca…) e `INTENS`
  (muy=1.5, super=1.5, demasiado=1.3). `puntuar(texto, explicar=False)` con
  ventana de negación (`negwin=3`) y multiplicador.
- **A.3 La ironía**: muestra el fallo del enfoque léxico con
  `"que bueno que se rompio el primer dia"`.

### `Untitled (3).ipynb` — **RNN desde cero**
- **Parte A – La recurrencia desde cero** (solo `numpy`):
  - `vocab` de 6 palabras, `onehot(w)`, estado oculto `H=4`.
  - Pesos `Wxh`, `Whh`, sesgo `b`. `rnn_forward(palabras)` con
    `h = tanh(Wxh @ onehot(w) + Whh @ h + b)`.

### `Untitled (4).ipynb` — RNN desde cero + **RNN con Keras**
- Repite la Parte A y agrega **Parte C – RNN con Keras**:
  - Datos `pos`/`neg`, vocabulario `stoi`, `enc(t)`, `pad_sequences(maxlen=4)`.
  - Modelo: `Embedding(output_dim=8)` → `SimpleRNN(16)` → `Dense(1, sigmoid)`.
  - `compile(optimizer="adam", loss="binary_crossentropy")`, `fit(epochs=120)`.
  - `predecir(t)` → probabilidad y etiqueta `POSITIVO`/`NEGATIVO`.

### `Untitled (5).ipynb` — **LSTM y GRU**
- **Parte A – LSTM por dentro** (solo `numpy`):
  - Explica compuertas: olvido (f), entrada (i), salida (o), candidato (g).
  - `sig(x)`, pesos `W = {k: (randn, zeros) for k in "fiog"}`, `lstm_step(x,h,c)`.
  - Demo del **desvanecimiento del gradiente**: LSTM (olvido=1) conserva memoria
    5.0 vs RNN simple que decae `tanh(0.9·h)` → 0.0687 en 20 pasos.

---

## 3. Material adicional en imágenes (`Contexto/*.jpeg`)

Capturas de notebooks del profesor que **completan el pipeline de preprocesamiento
y clasificación** (no están en los `.ipynb`):

- **Normalización**: `normalizar_texto(texto)` con `re.sub` (minúsculas, URLs →
  ` url `, menciones `@\w+` → ` user `, `unidecode` para tildes, puntuación,
  espacios).
- **Tokenización**: comparación `texto.split()` vs `word_tokenize(texto,
  language='spanish')`.
- **Stop Words**: `set(stopwords.words('spanish'))`, filtrado por comprensión de
  listas, y `difference_update({'no','ni','nunca','nada','sin','tampoco'})` para
  **no** eliminar negaciones.
- **Stemming**: `SnowballStemmer('spanish')` → `correr/corriendo/corrió` → `corr`.
- **Lematización**: `spacy` con `es_core_news_sm` → lemas correctos.
- **BoW**: `CountVectorizer`, matriz documento-término mostrada con `pandas`.
- **Similitud de coseno** y **TF-IDF** sobre el mismo corpus.
- **Naive Bayes (spam)**: `CountVectorizer` + `MultinomialNB` (pasos vectorizar →
  entrenar → predecir con `predict_proba`), y **variante Bernoulli**
  (`BernoulliNB` + `CountVectorizer(binary=True)`).
- **HMM / Viterbi**: mundo oculto (Lluvioso/Soleado × actividades), `pi`, matriz
  de transición `A`, matriz de emisión `B`, `muestrear(n_dias)`, y `forward(obs)`
  implementado a mano.

### Ejercicios propuestos en clase (🏋️)
El profesor deja ejercicios con el patrón `🏋️ Ejercicio N — Título` +
**"Consigna (en clase):"** y el código de solución como `# TODO 1:`, `# TODO 2:`.
Los identificados:
1. Tu propio corpus (BoW + coseno + TF-IDF).
2. Clasificador de sentimientos con Naive Bayes.
3. Tu propio mundo oculto (modificar `B`, recalcular `forward`).
4. Explora el espacio semántico / tu propia analogía (Word2Vec).
5. Juega con el número de temas (LDA con `n_components` 2 y 4).
6. Amplía el léxico / mejora la negación (manejar "pero").
7. Demuestra que el ORDEN importa (RNN: `["no","bueno"]` vs `["bueno","no"]`).
8. Enséñale palabras nuevas (reentrenar RNN de Keras).
9. Juega con la compuerta de olvido (LSTM forget gate).

---

## 4. Entorno técnico

- **Python 3.14** en un virtualenv (`enviroment/`) — visto en las rutas del profesor.
- Librerías: `numpy`, `pandas`, `scikit-learn 1.9.0`, `gensim 4.4.0`,
  `nltk 3.9.4`, `spacy` (`es_core_news_sm`), `tensorflow 2.21.0` / `keras`,
  `unidecode 1.4.0`.
- Convención: cada notebook instala sus dependencias en la primera celda con
  `!pip install ... -q` e imprime la versión.

---

## 5. Requisitos del proyecto final

> Consigna oficial completa en **[proyecto.md](./proyecto.md)**. Entrega y
> defensa: **13/07/2026**.

Sistema de PLN **de punta a punta** sobre texto en español, con **interfaz de uso**
y presentación con **demo en vivo**. Requisitos obligatorios:

1. **Pipeline de preprocesamiento** reutilizable (el del TP1: normalización →
   tokenización → stop words → stemming/lematización).
2. **Modelado de temas (LDA)** sobre el corpus.
3. **Análisis de sentimientos** (positivo / negativo / neutro; idealmente por
   aspecto).
4. **Comparación clásico vs. neuronal** con métricas: Naive Bayes vs. LSTM/GRU o
   Transformer afinado (p. ej. BETO). Métricas: exactitud, precisión, recall, F1 y
   matriz de confusión.
5. **Interfaz de uso funcional** (Gradio / Streamlit / ipywidgets), modo "una
   opinión" o modo "lote / panel" con CSV.
6. **Una única presentación final** (~8–10 min) con demo en vivo.
7. **Informe breve + repositorio de código.**

Se elige **1 de 12 casos de uso** (ver tabla en `proyecto.md`): voz del cliente,
marca en redes, triaje de tickets, quejas ciudadanas, turismo, cine, moderación,
reseñas falsas, noticias, encuestas, desinformación, apps móviles — o uno propio
equivalente.

### Mapa: lo avanzado → cada requisito

| Requisito del proyecto | Base ya vista en clase (secciones de este doc) |
|------------------------|-----------------------------------------------|
| Preprocesamiento | Normalización, tokenización, stop words, stemming, lematización (§3) |
| Representación | BoW, TF-IDF, coseno, Word2Vec (§1, §2) |
| Temas (LDA) | `Untitled (1).ipynb` — LDA (§2) |
| Sentimiento | Léxico (`Untitled (2)`) + Naive Bayes de sentimientos (§3) |
| Clásico vs. neuronal | Naive Bayes (§3) vs. RNN/LSTM en Keras (`Untitled (4)`,`(5)`) |
| Interfaz / Transformer (BETO) | **No visto en clase — a investigar/incorporar** |

**Decisiones pendientes con el usuario:** (a) qué caso de uso, (b) qué herramienta
de interfaz, (c) modelo neuronal (LSTM/GRU visto en clase vs. BETO/Transformer).

Mantener el **estilo del profesor** en todo el código (ver `CLAUDE.md`).
