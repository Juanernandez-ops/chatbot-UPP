from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Base de conocimiento: cada pregunta con sus variantes
preguntas = [
    "¿Cuál es el horario de la biblioteca?",
    "¿A qué hora abre la biblioteca?",
    "¿Hasta qué hora está abierta la biblioteca?",
    "¿Cómo pido mi kardex?",
    "¿Dónde solicito mi kardex?",
    "Necesito mi kardex",
    "¿Cuándo son las inscripciones?",
    "¿Cuál es la fecha límite para inscribirme?",
    "fechas de inscripción",
]

respuestas = [
    "La biblioteca abre de 8am a 8pm.",
    "La biblioteca abre de 8am a 8pm.",
    "La biblioteca abre de 8am a 8pm.",
    "Solicítalo en Control Escolar.",
    "Solicítalo en Control Escolar.",
    "Solicítalo en Control Escolar.",
    "En agosto y enero.",
    "En agosto y enero.",
    "En agosto y enero.",
]

# Entrenar el vectorizador TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(preguntas)

def responder(pregunta_usuario):
    x = vectorizer.transform([pregunta_usuario])
    similitudes = cosine_similarity(x, X)[0]
    idx = similitudes.argmax()
    score = similitudes[idx]
    if score >= 0.3:
        return respuestas[idx], preguntas[idx], round(score, 3)
    return "No tengo esa información.", None, round(score, 3)

# Pruebas con reformulaciones
pruebas = [
    "horario biblioteca",
    "a qué hora abre la biblio",
    "necesito mi kardex",
    "fechas para inscribirme",
    "capital de Francia",
]

for p in pruebas:
    r, match, score = responder(p)
    print(f"P: {p}")
    print(f"   Match: {match}  |  Similitud: {score}")
    print(f"   R: {r}\n")