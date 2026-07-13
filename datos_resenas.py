# ============================================================
# Corpus sintetico de resenas de e-commerce en espanol
# Caso de uso 1: Voz del cliente
# Cada resena tiene: texto, sentimiento (pos/neg/neu) y aspecto
# Se genera con plantillas para tener volumen y entrenar rapido
# ============================================================

import random                       # para combinar las plantillas al azar
import pandas as pd                 # para devolver el corpus como DataFrame

# Semilla fija para que el corpus sea siempre el mismo (reproducibilidad)
SEMILLA = 42

# --- Aspectos del producto (dominio e-commerce) ---
# Para cada aspecto tenemos frases positivas, negativas y neutras
PLANTILLAS = {
    "precio": {
        "pos": ["el precio es excelente", "muy barato para lo que ofrece",
                "una ganga, muy buen precio", "vale cada centavo",
                "el precio es justo y accesible", "buenisimo el precio"],
        "neg": ["el precio es carisimo", "muy caro para la calidad que tiene",
                "un robo, demasiado caro", "no vale lo que cuesta",
                "el precio es abusivo", "pague de mas por esto"],
        "neu": ["el precio es de 200 pesos", "tiene el precio de lista",
                "el precio aparece en la etiqueta"],
    },
    "calidad": {
        "pos": ["la calidad es excelente", "el material se siente solido y duradero",
                "un producto de primera calidad", "los acabados son perfectos",
                "muy buena calidad, se nota que es original", "la calidad supero mis expectativas"],
        "neg": ["la calidad es pesima", "el material se siente fragil y barato",
                "se rompio a los pocos dias", "los acabados son horribles",
                "muy mala calidad, parece falso", "la calidad es un desastre"],
        "neu": ["la calidad es la estandar del modelo", "el material es de plastico",
                "la calidad corresponde a la gama media"],
    },
    "envio": {
        "pos": ["el envio llego rapidisimo", "llego antes de lo esperado",
                "el envio fue veloz y seguro", "llego perfecto y a tiempo",
                "excelente envio, muy rapido", "el paquete llego intacto y pronto"],
        "neg": ["el envio llego tardisimo", "llego con muchos dias de retraso",
                "el envio fue lento y el paquete venia roto", "nunca llego a tiempo",
                "pesimo envio, demasiado lento", "el paquete llego danado"],
        "neu": ["el envio llego en una caja mediana", "lo enviaron por correo estandar",
                "el envio tardo lo indicado en la web"],
    },
    "atencion": {
        "pos": ["la atencion al cliente fue excelente", "me atendieron muy amables",
                "resolvieron mi duda al instante", "un servicio de atencion increible",
                "muy buena atencion, super amables", "la atencion fue rapida y cordial"],
        "neg": ["la atencion al cliente fue pesima", "me atendieron muy groseros",
                "nunca resolvieron mi problema", "un servicio de atencion horrible",
                "muy mala atencion, ni respondieron", "la atencion fue lenta y desganada"],
        "neu": ["la atencion es por chat", "me contacto un agente por correo",
                "la atencion funciona en horario de oficina"],
    },
}

# Conectores para unir dos frases y dar variedad al texto
CONECTORES = [". ", ", ademas ", " y ", ", aunque ", ". por otro lado, ", ", pero "]

# Palabras iniciales opcionales para que las frases no empiecen todas igual
INICIOS = ["", "", "la verdad ", "en general ", "sinceramente ", "para mi "]


def _mapear_a_3_clases(mezcla):
    # Recibe una lista de sentimientos parciales (pos/neg/neu) y decide el global
    # Si predominan positivos -> positivo; si negativos -> negativo; si empatan -> neutro
    pos = mezcla.count("pos")
    neg = mezcla.count("neg")
    if pos > neg:
        return "positivo"
    if neg > pos:
        return "negativo"
    return "neutro"


def generar_corpus(n=600):
    # Genera n resenas combinando 1 o 2 frases de aspectos distintos
    rng = random.Random(SEMILLA)         # generador propio con semilla fija
    aspectos = list(PLANTILLAS.keys())   # ["precio", "calidad", "envio", "atencion"]

    filas = []                           # aca vamos guardando cada resena
    for _ in range(n):
        # Elegimos cuantas frases tendra la resena (1 o 2)
        cuantas = rng.choice([1, 1, 2])          # mas peso a 1 frase
        aspectos_elegidos = rng.sample(aspectos, cuantas)

        partes = []                              # texto de cada frase
        sentimientos = []                        # sentimiento de cada frase
        for asp in aspectos_elegidos:
            # Elegimos la polaridad de la frase (positiva, negativa o neutra)
            polaridad = rng.choices(["pos", "neg", "neu"], weights=[4, 4, 2])[0]
            frase = rng.choice(PLANTILLAS[asp][polaridad])
            partes.append(frase)
            sentimientos.append(polaridad)

        # Unimos las frases con un inicio y un conector al azar
        texto = rng.choice(INICIOS) + partes[0]
        if len(partes) == 2:
            texto += rng.choice(CONECTORES) + partes[1]

        # El sentimiento global sale de la mezcla de las frases
        sentimiento = _mapear_a_3_clases(sentimientos)
        # El aspecto principal es el de la primera frase
        aspecto = aspectos_elegidos[0]

        filas.append({"texto": texto, "sentimiento": sentimiento, "aspecto": aspecto})

    df = pd.DataFrame(filas)
    return df


# Casos dificiles escritos a mano (negacion, ironia) para probar el sistema
CASOS_DIFICILES = [
    ("el producto no es malo, de hecho funciona bien", "positivo"),
    ("que bueno que se rompio el primer dia", "negativo"),
    ("no me gusto para nada, esperaba mucho mas", "negativo"),
    ("no puedo quejarme, todo llego perfecto", "positivo"),
    ("nunca mas compro aca, pesima experiencia", "negativo"),
    ("no esta mal el precio pero la calidad deja que desear", "negativo"),
]


if __name__ == "__main__":
    df = generar_corpus(600)
    print("Total de resenas:", len(df))
    print("Distribucion por sentimiento:")
    print(df["sentimiento"].value_counts())
    print("Distribucion por aspecto:")
    print(df["aspecto"].value_counts())
    print("Ejemplos:")
    print(df.head(8).to_string(index=False))
