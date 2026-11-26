import sys
import os

# Esto ayuda a Python a encontrar la carpeta src si el archivo está en la raíz
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from motor import MotorChatbot

# Asegúrate de que la ruta al faq.json sea la correcta desde donde ejecutas el script
ruta_faq = "data/faq.json" 

print("Iniciando el motor (esto puede tardar si es la primera vez porque descargará el modelo)...")
bot = MotorChatbot(ruta_faq=ruta_faq, umbral=0.60)
print("¡Motor iniciado correctamente!\n")

# Preguntas de prueba
# Preguntas basadas en tu JSON real
preguntas_prueba = [
    "hola, necesito ayuda",
    "quiero cambiar de tutor",
    "troné la tutoría, ¿ahora qué hago?",
    "no me salen las materias en el SIIUPP",
    "el profe no ha subido mi calificación",
    "quiero poner una queja",
    "¿cómo le hago para cambiarme de carrera?",
    "me quiero ir de la escuela un tiempo",
    "¿cómo saco mi título?" # <--- Esta sí está en tu JSON
]

for pregunta in preguntas_prueba:
    print(f"Usuario: {pregunta}")
    respuesta = bot.responder(pregunta)
    print(f"Bot (Similitud: {respuesta['similitud']}): {respuesta['respuesta'][:100]}...")
    print(f"Tema detectado: {respuesta.get('tema', 'N/A')}")
    print("-" * 50)