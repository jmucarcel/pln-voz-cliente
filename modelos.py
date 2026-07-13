# ============================================================
# Modelos del sistema de PLN (Voz del cliente)
#   - Naive Bayes (clasico) con TF-IDF
#   - LSTM (neuronal) con Keras
#   - LDA para modelado de temas
#   - Analisis de sentimiento lexico (diccionario, como en clase)
#   - Deteccion de aspectos por palabras clave
#   - Metricas de evaluacion (exactitud, precision, recall, F1, matriz)
# ============================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from preprocesamiento import preprocesar_texto, STOP_ES

# Semilla global para reproducibilidad
SEMILLA = 42
np.random.seed(SEMILLA)

# Orden fijo de las clases de sentimiento
CLASES = ["negativo", "neutro", "positivo"]
CLASE_A_ID = {c: i for i, c in enumerate(CLASES)}   # texto -> numero
ID_A_CLASE = {i: c for c, i in CLASE_A_ID.items()}  # numero -> texto


# ------------------------------------------------------------
# 1) Preparar los datos: limpiar y dividir en train / test
# ------------------------------------------------------------
def preparar_datos(df, test_size=0.25):
    # Aplicamos el pipeline de preprocesamiento a cada resena
    df = df.copy()
    df["texto_limpio"] = df["texto"].apply(preprocesar_texto)

    # Dividimos en entrenamiento y prueba, manteniendo la proporcion de clases
    train, test = train_test_split(
        df, test_size=test_size, random_state=SEMILLA, stratify=df["sentimiento"])
    return train, test


# ------------------------------------------------------------
# 2) Modelo CLASICO: TF-IDF + Naive Bayes
# ------------------------------------------------------------
def entrenar_naive_bayes(train):
    # Vectorizamos el texto limpio con TF-IDF (bolsa de palabras ponderada)
    vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2))
    X = vec.fit_transform(train["texto_limpio"])
    y = train["sentimiento"].values

    # Entrenamos el clasificador Naive Bayes multinomial
    modelo = MultinomialNB()
    modelo.fit(X, y)
    return modelo, vec


def predecir_nb(modelo, vec, textos_limpios):
    # Devuelve la lista de sentimientos predichos por Naive Bayes
    X = vec.transform(textos_limpios)
    return modelo.predict(X)


# ------------------------------------------------------------
# 3) Modelo NEURONAL: Embedding + LSTM (Keras)
# ------------------------------------------------------------
def entrenar_lstm(train, maxlen=20, epochs=25):
    # Importamos Keras aqui para no cargar tensorflow si no se usa
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"     # silencia los mensajes de tensorflow
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    # Fijamos semillas para reproducibilidad
    tf.random.set_seed(SEMILLA)

    # Tokenizador de Keras: convierte cada palabra en un numero
    tok = keras.preprocessing.text.Tokenizer(oov_token="<OOV>")
    tok.fit_on_texts(train["texto_limpio"])

    # Convertimos los textos en secuencias de numeros y las rellenamos a maxlen
    X = tok.texts_to_sequences(train["texto_limpio"])
    X = keras.preprocessing.sequence.pad_sequences(X, maxlen=maxlen, padding="pre")

    # Las etiquetas de texto pasan a numeros (negativo=0, neutro=1, positivo=2)
    y = np.array([CLASE_A_ID[c] for c in train["sentimiento"]])

    vocab = len(tok.word_index) + 1              # tamano del vocabulario

    # Construimos la red: Embedding -> LSTM -> capa densa de salida
    modelo = keras.Sequential([
        layers.Input(shape=(maxlen,)),
        layers.Embedding(input_dim=vocab, output_dim=16),   # palabra -> vector de 16
        layers.LSTM(32),                                    # lee la secuencia con memoria
        layers.Dense(3, activation="softmax")               # probabilidad de cada clase
    ])

    # Compilamos y entrenamos
    modelo.compile(optimizer="adam",
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    modelo.fit(X, y, epochs=epochs, verbose=0)               # entrenamiento silencioso

    # Guardamos el tokenizador y maxlen junto al modelo para usarlos al predecir
    return modelo, tok, maxlen


def predecir_lstm(modelo, tok, maxlen, textos_limpios):
    from tensorflow import keras
    # Convertimos los textos a secuencias con el mismo tokenizador
    X = tok.texts_to_sequences(textos_limpios)
    X = keras.preprocessing.sequence.pad_sequences(X, maxlen=maxlen, padding="pre")
    # La clase predicha es la de mayor probabilidad
    probs = modelo.predict(X, verbose=0)
    ids = probs.argmax(axis=1)
    return [ID_A_CLASE[i] for i in ids]


# ------------------------------------------------------------
# 4) Modelado de temas con LDA
# ------------------------------------------------------------
def entrenar_lda(df, n_temas=4):
    # Contamos las palabras (bolsa de palabras) quitando stop words
    textos_limpios = df["texto"].apply(preprocesar_texto)
    vec = CountVectorizer(stop_words=STOP_ES, min_df=2)
    X = vec.fit_transform(textos_limpios)
    palabras = vec.get_feature_names_out()

    # Entrenamos LDA para descubrir n_temas temas latentes
    lda = LatentDirichletAllocation(n_components=n_temas, random_state=SEMILLA,
                                    learning_method="batch", max_iter=50)
    lda.fit(X)

    # Extraemos las 7 palabras mas representativas de cada tema
    temas = []
    for comp in lda.components_:
        top = [palabras[i] for i in comp.argsort()[-7:][::-1]]
        temas.append(top)
    return lda, vec, temas


def tema_dominante(lda, vec, texto):
    # Devuelve el numero de tema dominante para un texto nuevo
    x = vec.transform([preprocesar_texto(texto)])
    dist = lda.transform(x)[0]
    return int(np.argmax(dist)), dist


# ------------------------------------------------------------
# 5) Analisis de sentimiento LEXICO (enfoque de diccionario)
# ------------------------------------------------------------
# Diccionario de polaridad (como el visto en clase, ampliado)
LEX = {
    "excelente": 2, "buenisimo": 2, "increible": 2, "perfecto": 2, "perfectos": 2,
    "bueno": 1, "buena": 1, "amable": 1, "amables": 1, "rapido": 1, "rapidisimo": 2,
    "barato": 1, "solido": 1, "duradero": 1, "justo": 1, "veloz": 1, "cordial": 1,
    "malo": -1, "mala": -1, "pesimo": -2, "pesima": -2, "horrible": -2, "horribles": -2,
    "caro": -1, "carisimo": -2, "lento": -1, "fragil": -1, "roto": -1, "danado": -1,
    "grosero": -1, "groseros": -1, "abusivo": -2, "desastre": -2, "robo": -2, "falso": -1,
}
NEG = {"no", "ni", "nunca", "nada", "sin", "tampoco", "jamas"}


def sentimiento_lexico(texto):
    # Puntua un texto sumando la polaridad de sus palabras, con ventana de negacion
    palabras = texto.lower().replace(",", " ").replace(".", " ").split()
    score = 0.0
    negwin = 0
    for w in palabras:
        if w in NEG:              # si hay negacion, invierte las 3 palabras siguientes
            negwin = 3
            continue
        if w in LEX:
            val = LEX[w] * (-1 if negwin > 0 else 1)
            score += val
            negwin = 0
        else:
            if negwin > 0:
                negwin -= 1
    etiqueta = "positivo" if score > 0 else "negativo" if score < 0 else "neutro"
    return round(score, 2), etiqueta


# ------------------------------------------------------------
# 6) Deteccion de aspectos por palabras clave
# ------------------------------------------------------------
ASPECTOS_CLAVE = {
    "precio": ["precio", "caro", "barato", "carisimo", "ganga", "cuesta", "vale", "pesos"],
    "calidad": ["calidad", "material", "acabados", "solido", "fragil", "roto", "duradero"],
    "envio": ["envio", "llego", "paquete", "entrega", "correo", "retraso", "tarde"],
    "atencion": ["atencion", "atendieron", "servicio", "agente", "respondieron", "chat"],
}


def detectar_aspectos(texto):
    # Devuelve la lista de aspectos mencionados en el texto
    t = texto.lower()
    encontrados = []
    for aspecto, claves in ASPECTOS_CLAVE.items():
        if any(k in t for k in claves):
            encontrados.append(aspecto)
    return encontrados if encontrados else ["general"]


# ------------------------------------------------------------
# 7) Metricas de evaluacion
# ------------------------------------------------------------
def evaluar(y_true, y_pred, nombre="modelo"):
    # Calcula las metricas pedidas por el proyecto
    metricas = {
        "modelo": nombre,
        "exactitud": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    matriz = confusion_matrix(y_true, y_pred, labels=CLASES)
    reporte = classification_report(y_true, y_pred, labels=CLASES, zero_division=0)
    return metricas, matriz, reporte
