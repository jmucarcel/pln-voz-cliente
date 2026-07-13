# Speech de defensa — Proyecto Final PLN
### "Voz del cliente": análisis automático de reseñas de e-commerce en español
> Duración objetivo: **8–10 min** + preguntas. Sigue los 7 puntos de la consigna.
> **Regla de oro: lo que digo acá es EXACTAMENTE lo que muestra el código y el notebook. Cero divergencia.**

---

## ⏱️ 0. Apertura (20 seg)
> "Buenas. Mi proyecto es un sistema de PLN de punta a punta que toma reseñas de
> productos en español y las analiza automáticamente: detecta el **sentimiento**, el
> **tema** del que se habla y los **aspectos** (precio, calidad, envío, atención).
> Lo importante es que hice **dos versiones para compararlas**: una con **datos
> sintéticos** que generé yo, y otra con **datos reales de Amazon**. Y comparo dos
> familias de modelos: uno **clásico** (Naive Bayes) y uno **neuronal** (LSTM).
> Al final lo muestro funcionando en una **interfaz** en vivo."

---

## ⏱️ 1. El problema y para quién (1 min)
> "El caso de uso es **la voz del cliente en e-commerce**. Una tienda recibe miles
> de reseñas y no puede leerlas todas a mano. El sistema resuelve tres preguntas de
> negocio:
> 1. ¿El cliente quedó **contento o no**? (sentimiento)
> 2. ¿De qué se **queja o felicita**? (aspecto: precio, calidad, envío, atención)
> 3. ¿Cuáles son los **temas** que aparecen en todo el corpus? (LDA)
>
> Sirve para priorizar reclamos, medir satisfacción y detectar problemas de
> logística o calidad sin leer reseña por reseña."

---

## ⏱️ 2. Los datos (1.5 min)
> "Trabajé con **dos corpus** a propósito, para comparar.
>
> **(a) Sintético:** lo generé con plantillas por aspecto (precio, calidad, envío,
> atención), combinando frases positivas, negativas y neutras. Son **600 reseñas**
> con etiqueta perfecta (gold). Ventaja: control total y balance; desventaja: es
> 'fácil', el lenguaje es limpio.
>
> **(b) Real:** descargué el dataset **Amazon Reviews Multi en español** (subconjunto
> `SetFit/amazon_reviews_multi_es` de Hugging Face), **5000 reseñas reales** con
> estrellas de 1 a 5. Las mapeé a tres clases: **1–2★ negativo, 3★ neutro,
> 4–5★ positivo**. Acá aparece el lenguaje real: ironía, negación, errores de
> ortografía, reseñas ambiguas.
>
> A los dos les apliqué exactamente el **mismo pipeline**, para que la comparación
> sea justa."

---

## ⏱️ 3. El pipeline paso a paso (2 min)
> "El pipeline es **reutilizable** (un solo módulo `preprocesamiento.py`) y tiene
> cinco pasos, los mismos que vimos en clase:
>
> 1. **Normalización**: minúsculas, saco URLs y menciones, quito tildes con
>    unidecode, saco puntuación.
> 2. **Tokenización**: divido en palabras.
> 3. **Stop words**: elimino palabras vacías… **pero conservo las negaciones**
>    ('no', 'ni', 'nunca', 'nada', 'sin'). Esto es clave: si borro el 'no',
>    'no es bueno' se convierte en 'bueno' y arruino el sentimiento.
> 4. **Stemming**: reduzco a la raíz con Snowball ('excelente'→'excelent').
>
> Después viene la **representación numérica**:
> - Para el modelo clásico uso **TF-IDF** (bolsa de palabras ponderada, con
>   bigramas).
> - Para el neuronal uso **embeddings**: cada palabra se vuelve un vector denso que
>   el LSTM aprende. Ese es el salto conceptual de embeddings que vimos con Word2Vec.
>
> Y sobre el corpus completo corro **LDA** para el modelado de temas."

**(Mostrar en el notebook: una reseña cruda → normalizada → tokens → stems.)**

> "Con **LDA** pido 4 temas y el modelo, sin que yo le diga nada, agrupa las palabras
> alrededor de **envío/entrega, precio, calidad y atención** — que son justo los
> aspectos del negocio. Eso valida que el corpus tiene estructura temática."

---

## ⏱️ 4. Sentimiento y la comparación de modelos (2 min) — **el corazón**
> "Para el sentimiento probé **tres enfoques**, de menor a mayor potencia:
>
> 1. **Léxico** (diccionario con negación e intensificadores, el de clase):
>    transparente pero se rompe con la ironía.
> 2. **Clásico — Naive Bayes** sobre TF-IDF.
> 3. **Neuronal — LSTM** (Embedding → LSTM → capa softmax de 3 clases).
>
> Los evalué con **exactitud, precisión, recall, F1-macro y matriz de confusión**.
> Estos son los resultados **reales** de mi corrida:

| Corpus | Modelo | Exactitud | F1-macro |
|---|---|---|---|
| Sintético | Naive Bayes | 0.873 | 0.862 |
| Sintético | **LSTM** | **0.960** | **0.957** |
| Real | **Naive Bayes** | **0.675** | 0.503 |
| Real | LSTM | 0.592 | **0.542** |

> "Hay **dos lecturas** importantes:
>
> **Primera — sintético vs. real:** en sintético todo vuela (LSTM 0.96), pero en
> datos reales **todo baja fuerte** (de 0.96 a ~0.6). Esa caída es el mensaje central:
> **los datos sintéticos inflan las métricas**; el mundo real —con ironía, negación
> y reseñas de 3 estrellas ambiguas— es mucho más difícil. Si solo hubiera mostrado
> el sintético, habría vendido un número engañoso.
>
> **Segunda — clásico vs. neuronal en real:** acá hay un matiz honesto. Naive Bayes
> tiene **más exactitud** (0.675) porque acierta las clases mayoritarias, pero su
> **F1-macro es bajo (0.50)**: falla en la clase 'neutro'. El **LSTM** tiene menos
> exactitud (0.59) pero **mejor F1-macro (0.54)**: está **más balanceado entre las
> tres clases**. O sea: si me importa tratar bien las tres clases, gana el neuronal;
> si solo miro el acierto global, gana el clásico. Por eso reporto F1-macro y no solo
> exactitud."

**(Mostrar las matrices de confusión: se ve que 'neutro' es la clase que todos
confunden — el 3★ real es ambiguo hasta para un humano.)**

---

## ⏱️ 5. DEMOSTRACIÓN EN VIVO (2 min) — **lo más importante**
> "Ahora lo muestro funcionando. Esta es la **interfaz en Gradio**. Fíjense que para
> cada reseña muestro **dos opiniones**: la del modelo **Naive Bayes** (que aprende
> de los datos) y la del enfoque **léxico** (reglas con diccionario y negación). Eso
> nos deja ver cuándo coinciden y cuándo no."

**Modo "una opinión" — pegar estos 4 ejemplos EN ESTE ORDEN** *(salidas verificadas,
son las que va a mostrar la interfaz):*

1. `"el envio llego rapidisimo y el producto es excelente"`
   → **NB: 🟢 positivo · Léxico: 🟢 positivo (+4)**. Aspectos: envío + calidad.
   *(Caso fácil: los dos aciertan y coinciden.)*
2. `"carisimo y encima la atencion fue pesima"`
   → **NB: 🔴 negativo · Léxico: 🔴 negativo (−4)**. Aspectos: precio + atención.
   *(Negativo claro: los dos coinciden.)*
3. `"el producto no es malo, de hecho funciona bien"` — **la negación**
   → **NB: 🔴 negativo · Léxico: 🟢 positivo (+1)**.
   *"Acá los modelos DISCREPAN, y es lo interesante. El **léxico**, gracias a la
   **ventana de negación** que conservé en el pipeline, entiende que 'no es malo' es
   **positivo**. El **Naive Bayes**, en cambio, ve las palabras 'no' y 'malo' y se
   inclina a negativo. Esto demuestra POR QUÉ el manejo explícito de la negación
   importa: un modelo estadístico solo no la resuelve."*
4. `"que bueno que se rompio el primer dia"` — **la ironía (limitación honesta)**
   → **NB: 🔴 negativo · Léxico: 🟢 positivo (+1)**.
   *"Este es un caso que quiero mostrar como límite. Es **ironía**. El léxico se deja
   engañar por la palabra 'bueno' y dice positivo. El NB dice negativo, pero **no es
   porque entienda la ironía**, sino por las palabras 'rompió / primer día'. Ninguno
   de los dos entiende ironía de verdad — es una limitación conocida del área."*

> **Cierre del punto:** "O sea que **no hay un ganador absoluto**: el léxico maneja
> mejor la negación, el NB aprende patrones de los datos. Son **complementarios**, y
> por eso los muestro juntos."

**Modo "lote / panel" — subir un CSV:**
> "En el segundo modo subo un **CSV con muchas reseñas** y la interfaz me devuelve el
> **% por sentimiento**, los **temas principales del LDA** y **ejemplos
> representativos**. Esto es lo que usaría un analista de la tienda para tener el
> pulso del día."

---

## ⏱️ 6. Desafíos y decisiones (1 min)
> "Los desafíos principales fueron:
> - **Negación**: la maneja el enfoque **léxico** con una ventana de negación de 3
>   palabras (y conservo las negaciones en las stop words); el Naive Bayes solo no
>   siempre la capta. Por eso muestro los dos juntos.
> - **Ironía**: no la resuelve ninguno de los dos — la muestro como limitación honesta.
> - **Ambigüedad del 'neutro' (3★)**: es la clase más confundida, por eso reporto
>   F1-macro.
> - **Sintético vs. real**: decidí mostrar los dos para no engañarme con métricas
>   fáciles.
> - **Modelo neuronal**: elegí LSTM (visto en clase) en vez de un Transformer tipo
>   BETO por tiempo y por costo de cómputo; queda como mejora futura."

---

## ⏱️ 7. Conclusiones, limitaciones y mejoras (40 seg)
> "**Conclusión:** el sistema hace el ciclo completo —limpieza, temas, sentimiento y
> clasificación— y funciona en una interfaz usable. **La lección técnica más fuerte
> es que los datos reales importan**: pasamos de 0.96 a 0.6 y eso es lo honesto.
>
> **Limitaciones:** ironía, sarcasmo y la clase neutro.
>
> **Mejoras futuras:** afinar un Transformer en español (BETO), análisis de
> sentimiento **por aspecto** más fino, y más datos reales etiquetados.
>
> Gracias, quedo para las preguntas."

---

## 🎯 Posibles preguntas del profesor (prepararlas)
- **¿Por qué F1-macro y no exactitud?** → Porque las clases están desbalanceadas en
  la práctica y la exactitud premia a la mayoritaria; F1-macro mide las tres parejo.
- **¿Por qué el LSTM pierde en exactitud en real?** → Tengo pocas épocas y un vocab
  grande; el LSTM reparte mejor entre clases (mejor F1) pero NB explota la frecuencia.
- **¿Cómo conservás la negación?** → Saco 'no/ni/nunca...' de las stop words y el
  léxico tiene ventana de negación de 3 palabras.
- **¿El LDA cómo elige los temas?** → No los elijo yo; agrupa palabras que coocurren.
  Le pedí 4 temas y salieron alineados con los aspectos.
- **¿Los datos sintéticos no son trampa?** → Al revés: los uso justamente para
  demostrar que inflan métricas y por eso valido contra datos reales.

---

## ✅ Checklist de requisitos (mencionar que TODOS están)
1. Pipeline de preprocesamiento reutilizable ✔ (`preprocesamiento.py`)
2. Modelado de temas LDA ✔ (`modelos.py` / notebook)
3. Análisis de sentimientos ✔ (léxico + NB + LSTM)
4. Comparación clásico vs. neuronal con métricas ✔ (tabla + matrices)
5. Interfaz de uso funcional ✔ (Gradio: "una opinión" + "lote/panel")
6. Presentación con demo en vivo ✔ (esta)
7. Informe breve + repositorio ✔ (README + GitHub)
