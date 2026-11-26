from sentence_transformers import SentenceTransformer, util

print("Cargando modelo...")
modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

preguntas = [
    "¿Cuál es el horario de la biblioteca?",
    "¿Cómo pido mi kardex?",
    "¿Cuándo son las inscripciones?",
]
respuestas = [
    "La biblioteca abre de 8am a 8pm.",
    "Solicítalo en Control Escolar.",
    "En agosto y enero.",
]

emb = modelo.encode(preguntas, convert_to_tensor=True)

def responder(p):
    e = modelo.encode(p, convert_to_tensor=True)
    sim = util.cos_sim(e, emb)[0]
    idx = sim.argmax().item()
    if sim[idx] >= 0.6:
        return respuestas[idx]
    return "No tengo esa información."

print(responder("¿A qué hora abre la biblio?"))
print(responder("Necesito mi kardex"))
print(responder("fechas para inscribirme"))