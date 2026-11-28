import os
import sys
from flask import Flask, render_template, request, jsonify
from waitress import serve

# Importar el motor
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from src.motor import MotorChatbot

app = Flask(__name__)

# Rutas absolutas
ruta_actual = os.path.dirname(os.path.abspath(__file__))
ruta_faq = os.path.join(ruta_actual, "data", "faq.json")
ruta_db = os.path.join(ruta_actual, "chroma_db")

# Iniciamos el motor
bot = MotorChatbot(ruta_faq=ruta_faq, ruta_db=ruta_db, umbral_faq=0.80, umbral_pdf=0.42, top_k=4)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/preguntar", methods=["POST"])
def preguntar():
    data = request.get_json(silent=True) or {}
    pregunta = str(data.get("pregunta", "")).strip()[:500]
    historial = data.get("historial", [])

    if not isinstance(historial, list):
        historial = []

    if not pregunta:
        return jsonify({"respuesta": "Por favor, escribe una pregunta.", "tema": "", "similitud": 0})

    try:
        resultado = bot.responder(pregunta, historial[-6:])
        return jsonify(resultado)
    except Exception as e:
        print(f"Error en el servidor: {e}")
        return jsonify({
            "respuesta": "Lo siento, estoy teniendo problemas técnicos. Por favor, intenta de nuevo en un momento.",
            "tema": "Error",
            "similitud": 0,
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Servidor iniciado en el puerto {port}")
    serve(app, host="0.0.0.0", port=port, threads=8)