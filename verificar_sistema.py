# verificar_sistema.py
"""Prueba de pre-vuelo local: gasta SOLO 1 petición de Gemini antes de hacer git push."""
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from src.motor import MotorChatbot


def main():
    print("=== 1. INICIALIZANDO MOTOR EN LOCAL ===")
    bot = MotorChatbot(
        ruta_faq="data/faq.json",
        ruta_db="./chroma_db",
        umbral_faq=0.80,
        umbral_pdf=0.46,
        top_k=5,
    )
    salud = bot.estado_salud()
    for k, v in salud.items():
        print(f"  {k}: {v}")

    errores = []
    if not salud["api_key_configurada"]:
        errores.append("Falta GEMINI_API_KEY en tu archivo .env local.")
    if not salud["chroma_disponible"] or salud["chroma_docs"] == 0:
        errores.append("chroma_db no está cargada o está vacía. Ejecuta 'python ingesta.py'.")
    if salud["chroma_space"] != "cosine":
        errores.append(f"chroma_db usa '{salud['chroma_space']}' en vez de 'cosine'. Re-ejecuta 'python ingesta.py'.")

    print("\n=== 2. AUDITORÍA DE RECUPERACIÓN CHROMADB (0 llamadas a Gemini) ===")
    pruebas_rag = [
        "¿Cuál es la calificación mínima aprobatoria en la UPP?",
        "¿Cuántas oportunidades tengo para acreditar una asignatura?",
        "¿Qué porcentaje de asistencia necesito para tener derecho a evaluación?",
        "¿En qué casos procede la baja definitiva de un estudiante?",
        "¿Cuáles son los requisitos para realizar la estadía profesional?",
        "¿Cuánto cuesta la inscripción en la UNAM?",
    ]
    for q in pruebas_rag:
        emb = bot.modelo.encode(q, normalize_embeddings=True)
        res = bot.coleccion.query(
            query_embeddings=[emb.tolist()],
            n_results=1,
            include=["documents", "distances"],
        )
        doc = res["documents"][0][0].replace("\n", " ")[:140]
        sim = 1.0 - float(res["distances"][0][0]) if salud["chroma_space"] == "cosine" else -1
        marca = "PASS" if sim >= bot.umbral_pdf else "RECHAZADA"
        print(f"  [{marca} | sim={sim:.3f}] {q}")
        print(f"     -> {doc}...")

    print("\n=== 3. PRUEBA ÚNICA DE GEMINI (1 sola petición) ===")
    if salud["api_key_configurada"]:
        try:
            texto, modelo = bot._llamar_ia(
                "Eres un asistente académico de la UPP.",
                "Responde únicamente con la palabra: OPERATIVO",
            )
            print(f"  ✅ Gemini respondió OK con modelo '{modelo}': {texto}")
        except Exception as e:
            errores.append(f"Gemini falló en prueba unitaria: {e}")

    print("\n=== VEREDICTO PRE-VUELO ===")
    if errores:
        print("❌ NO HAGAS GIT PUSH TODAVÍA. Corrige primero:")
        for e in errores:
            print(f"   - {e}")
        sys.exit(1)
    else:
        print("✅ TODO LISTO. Ya puedes hacer git add, commit y push a Railway.")


if __name__ == "__main__":
    main()