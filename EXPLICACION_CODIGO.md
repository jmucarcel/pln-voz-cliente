# Explicación del código paso a paso

Guía para **entender y explicar** cada archivo `.py` del proyecto en la defensa.
Se recorre en el mismo orden en que fluyen los datos.

---

## 1. `preprocesamiento.py` — la limpieza del texto

**Qué es:** el pipeline reutilizable. Convierte texto crudo en tokens listos para
los modelos. Es el mismo que vimos en clase.

**Paso a paso:**
1. `STOP_ES` — lista de palabras vacías en español (artículos, preposiciones…).
2. `NEGACIONES` — se **quitan** de las stop words las negaciones (`no, ni, nunca…`).
   *Por qué:* si borro el "no", "no es bueno" queda "es bueno" y el sentimiento se
   invierte. **Este es el punto que hay que saber explicar.**
3. `normalizar_texto()` — 5 sub-pasos con expresiones regulares:
   - minúsculas → quita URLs → quita menciones `@` → quita tildes (`unidecode`) →
     quita puntuación → colapsa espacios.
4. `tokenizar()` — divide el texto en una lista de palabras (`split`).
5. `quitar_stopwords()` — filtra las vacías conservando las negaciones.
6. `aplicar_stemming()` — reduce cada palabra a su raíz con **Snowball**
   (`corriendo → corr`). El stemmer se crea una sola vez (más rápido).
7. `preprocesar()` — encadena todo: normalizar → tokenizar → stopwords → stemming.
8. `preprocesar_texto()` — igual pero devuelve un string (lo piden los vectorizadores).

> **Frase para la defensa:** "Todo el sistema entra por este módulo; es el único
> lugar donde se limpia el texto, por eso es reutilizable."

---

## 2. `datos_resenas.py` — el corpus SINTÉTICO

**Qué es:** genera reseñas de mentira pero realistas, con etiqueta perfecta.

**Paso a paso:**
1. `PLANTILLAS` — diccionario con frases positivas/negativas/neutras por cada
   aspecto (precio, calidad, envío, atención).
2. `CONECTORES` e `INICIOS` — para que las frases no sean todas iguales.
3. `_mapear_a_3_clases()` — si una reseña mezcla dos frases, decide el sentimiento
   global (gana la mayoría; si empatan, neutro).
4. `generar_corpus(n)` — arma `n` reseñas:
   - elige 1 o 2 aspectos al azar (con semilla fija = reproducible),
   - elige la polaridad de cada frase,
   - las une con un conector,
   - devuelve un `DataFrame` con columnas `texto`, `sentimiento`, `aspecto`.
5. `CASOS_DIFICILES` — ejemplos a mano con negación e ironía para probar el sistema.

> **Frase:** "El sintético lo controlo yo; sirve como escenario fácil de referencia."

---

## 3. `datos_reales.py` — el corpus REAL

**Qué es:** descarga reseñas reales de Amazon en español (Hugging Face).

**Paso a paso:**
1. `URL` — apunta al archivo `test.jsonl` del dataset `amazon_reviews_multi_es`.
2. `_descargar_si_falta()` — descarga solo la primera vez y guarda en `data/`
   (caché: las siguientes veces usa la copia local).
3. `_estrellas_a_sentimiento()` — convierte estrellas a 3 clases:
   **1–2★ → negativo, 3★ → neutro, 4–5★ → positivo.**
4. `cargar_corpus(n)` — lee el `.jsonl` línea por línea, arma el `DataFrame` con el
   **mismo formato** que el sintético (para poder comparar), y detecta el aspecto.

> **Frase:** "Uso exactamente el mismo formato que el sintético para que la
> comparación sea justa: solo cambian los datos, no el pipeline."

---

## 4. `modelos.py` — el corazón del sistema

**Qué es:** todos los modelos y las métricas.

**Paso a paso por bloques:**

1. **`CLASES` y diccionarios** — orden fijo de las clases y su traducción a números
   (los modelos neuronales trabajan con números, no con texto).

2. **`preparar_datos()`** — aplica el pipeline a cada reseña y divide en
   **entrenamiento (75 %) y prueba (25 %)** con `train_test_split`, manteniendo la
   proporción de clases (`stratify`).

3. **Naive Bayes (clásico):**
   - `entrenar_naive_bayes()` — vectoriza con **TF-IDF** (con bigramas) y entrena
     `MultinomialNB`.
   - `predecir_nb()` — vectoriza el texto nuevo y predice.
   - *Idea:* aprende qué palabras aparecen más en cada clase.

4. **LSTM (neuronal):**
   - `entrenar_lstm()` — tokeniza con Keras, rellena las secuencias (`pad_sequences`)
     y construye la red: **Embedding → LSTM → capa densa softmax de 3 clases**.
   - `predecir_lstm()` — la clase predicha es la de mayor probabilidad (`argmax`).
   - *Idea:* lee la reseña palabra por palabra con memoria (por eso capta el orden).

5. **LDA (temas):**
   - `entrenar_lda()` — cuenta palabras (`CountVectorizer`) y entrena
     `LatentDirichletAllocation`; devuelve las 7 palabras top de cada tema.
   - `tema_dominante()` — para un texto nuevo, dice a qué tema pertenece más.

6. **Léxico (`sentimiento_lexico`):**
   - Diccionario `LEX` de polaridad + `NEG` de negaciones.
   - Recorre las palabras sumando polaridad; si detecta una negación, **invierte**
     las siguientes 3 palabras (ventana de negación).

7. **Aspectos (`detectar_aspectos`):** busca palabras clave por aspecto.

8. **Métricas (`evaluar`):** calcula **exactitud, precisión, recall, F1-macro** y la
   **matriz de confusión**.

> **Frase:** "Tres enfoques de menor a mayor potencia: léxico (reglas), Naive Bayes
> (estadística) y LSTM (red neuronal)."

---

## 5. `comparar.py` — el experimento

**Qué es:** corre todo y produce la tabla y las matrices de confusión.

**Paso a paso:**
1. `graficar_matriz()` — dibuja y guarda una matriz de confusión como imagen.
2. `evaluar_corpus()` — para un corpus: entrena NB y LSTM, los evalúa y guarda sus
   matrices.
3. `main()` — corre lo anterior sobre el corpus **sintético** y el **real**, arma la
   **tabla comparativa final** y la guarda en `figuras/metricas.csv`.

> **Frase:** "Este script genera exactamente los números de la presentación."

---

## 6. `app.py` — la interfaz (Gradio)

**Qué es:** la aplicación que usa una persona no técnica.

**Paso a paso:**
1. **Al arrancar** entrena los modelos sobre el corpus real (NB + LDA).
2. `analizar_una(texto)` — modo "una opinión": limpia el texto, predice con Naive
   Bayes y con el léxico, detecta aspectos y el tema; devuelve todo en Markdown.
3. `analizar_lote(archivo)` — modo "panel": lee un CSV, predice todas las reseñas y
   arma un resumen con **% por sentimiento, temas y ejemplos**.
4. `gr.Blocks(...)` — construye la interfaz con dos pestañas y los ejemplos.
5. `demo.launch(share=True)` — levanta la app y genera el enlace público.

> **Frase:** "Muestro Naive Bayes y léxico juntos para que se vea cuándo discrepan,
> por ejemplo con la negación."
