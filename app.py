from flask import Flask, render_template, request, jsonify
import sys
import os
from waitress import serve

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

# ... (tu código de Flask y las rutas) ...

# --- INICIO DEL BLOQUE DE AUTO-INGESTA ---
# Si la carpeta chroma_db no existe en el servidor, la creamos
if not os.path.exists("chroma_db"):
    print("🔨 Construyendo base de datos por primera vez en el servidor...")
    import ingesta
    ingesta.construir_base_vectorial("data")
    print("✅ Base de datos creada.")
# --- FIN DEL BLOQUE ---

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Servidor iniciado en el puerto {port}")
    serve(app, host='0.0.0.0', port=port, threads=8)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    serve(app, host='0.0.0.0', port=port, threads=8)