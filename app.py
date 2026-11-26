from flask import Flask, render_template, request, jsonify
import sys
import os

# Importar el motor
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.motor import MotorChatbot

app = Flask(__name__)

# Rutas absolutas para que Flask no se pierda en Windows
ruta_actual = os.path.dirname(os.path.abspath(__file__))
ruta_faq = os.path.join(ruta_actual, "data", "faq.json")
ruta_db = os.path.join(ruta_actual, "chroma_db")

# Iniciamos el motor con umbrales más bajos para el RAG
bot = MotorChatbot(ruta_faq=ruta_faq, ruta_db=ruta_db, umbral_faq=0.70, umbral_pdf=0.40)
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/preguntar", methods=["POST"])
def preguntar():
    data = request.get_json()
    pregunta = data.get("pregunta", "").strip()
    
    if not pregunta:
        return jsonify({"respuesta": "Por favor, escribe una pregunta.", "tema": "", "similitud": 0})
    
    resultado = bot.responder(pregunta)
    return jsonify(resultado)

if __name__ == "__main__":
    # Render asigna el puerto en la variable de entorno PORT. Si no existe, usa 5000 para local.
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Servidor iniciado en el puerto {port}")
    # Escuchar en 0.0.0.0 es obligatorio para que Render detecte la app
    serve(app, host='0.0.0.0', port=port, threads=8)