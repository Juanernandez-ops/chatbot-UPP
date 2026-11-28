import json
import chromadb
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util

load_dotenv()

class MotorChatbot:
    def __init__(self, ruta_faq="data/faq.json", ruta_db="./chroma_db", umbral_faq=0.70, umbral_pdf=0.40):
        self.umbral_faq = umbral_faq
        self.umbral_pdf = umbral_pdf
        self.modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        # Usamos el SDK de OpenAI apuntando a Groq (es el más estable)
        api_key = os.getenv("GROQ_API_KEY")
        self.cliente_ia = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            timeout=60.0,
            max_retries=3 # Reintenta automáticamente si falla la red
        )
        
        self.faq = self._cargar_faq(ruta_faq)
        self.variantes = []
        self.respuestas = []
        self.temas = []
        self._construir_indice()
        
        print("🔍 Iniciando conexión con la base de datos...")
        try:
            ruta_absoluta_db = os.path.abspath(ruta_db)
            self.cliente = chromadb.PersistentClient(path=ruta_absoluta_db)
            self.coleccion = self.cliente.get_collection("reglamento_upp")
            print(f"✅ Base de datos conectada. Documentos disponibles: {self.coleccion.count()}")
            self.pdf_disponible = True
        except Exception as e:
            print(f"❌ ERROR al conectar con la base: {e}")
            self.pdf_disponible = False

    def _cargar_faq(self, ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)

    def _construir_indice(self):
        for item in self.faq:
            for variante in item["variantes"]:
                self.variantes.append(variante)
                self.respuestas.append(item["respuesta"])
                self.temas.append(item.get("categoria", "General"))
        self.embeddings = self.modelo.encode(self.variantes, convert_to_tensor=True)

    def _buscar_en_faq(self, pregunta):
        emb = self.modelo.encode(pregunta, convert_to_tensor=True)
        similitudes = util.cos_sim(emb, self.embeddings)[0]
        idx = similitudes.argmax().item()
        score = similitudes[idx].item()
        
        if score >= self.umbral_faq:
            return {
                "respuesta": self.respuestas[idx],
                "similitud": round(score, 3),
                "tema": self.temas[idx],
                "fuente": "FAQ Rápido"
            }
        return None

    def _buscar_en_documentos(self, pregunta, historial):
        if not self.pdf_disponible:
            return None
            
        emb_pregunta = self.modelo.encode(pregunta)
        resultados = self.coleccion.query(query_embeddings=[emb_pregunta.tolist()], n_results=1)
        
        if resultados and resultados['documents'] and resultados['documents'][0]:
            mejor_similitud = 0
            mejor_documento = None
            
            for i, doc in enumerate(resultados['documents'][0]):
                emb_doc = self.modelo.encode(doc)
                similitud = util.cos_sim(emb_pregunta, emb_doc).item()
                if similitud > mejor_similitud:
                    mejor_similitud = similitud
                    mejor_documento = doc
            
            if mejor_similitud >= self.umbral_pdf:
                print("🤖 Generando respuesta con IA (RAG)...")
                
                prompt_sistema = (
                    "Eres el asistente académico virtual de la UPP. Responde la pregunta del alumno de forma amigable, clara y concisa. "
                    "Usa la información del reglamento que se te proporciona. No inventes información."
                )
                
                contexto_historial = ""
                for msg in historial[-4:]:
                    rol = "Alumno" if msg["role"] == "user" else "Asistente"
                    contexto_historial += f"{rol}: {msg['content']}\n"
                
                prompt_usuario = (
                    f"Historial de la conversación:\n{contexto_historial}\n\n"
                    f"Texto del reglamento:\n{mejor_documento}\n\n"
                    f"Pregunta actual del alumno: {pregunta}"
                )
                
                try:
                    respuesta_ia = self.cliente_ia.chat.completions.create(
                        messages=[
                            {"role": "system", "content": prompt_sistema},
                            {"role": "user", "content": prompt_usuario}
                        ],
                        model="openai/gpt-oss-20b", # Modelo estable
                        temperature=0.3,
                        max_tokens=500
                    )
                    texto_final = respuesta_ia.choices[0].message.content
                    return {
                        "respuesta": texto_final,
                        "similitud": round(mejor_similitud, 3),
                        "tema": "Respuesta Inteligente",
                        "fuente": "Reglamento Oficial"
                    }
                except Exception as e:
                    print(f"❌ ERROR CON GROQ (RAG): {e}")
                    return {
                        "respuesta": "Lo siento, en este momento estoy teniendo problemas para consultar el reglamento. Por favor, intenta de nuevo en un par de minutos o acude a Control Escolar.",
                        "similitud": round(mejor_similitud, 3),
                        "tema": "Aviso del Sistema",
                        "fuente": "Sistema"
                    }
        return None

    def responder(self, pregunta_usuario, historial=[]):
        # 1. Buscar en el JSON (rápido)
        res_faq = self._buscar_en_faq(pregunta_usuario)
        if res_faq:
            return res_faq
        
        # 2. Memoria: Solo si la pregunta es MUY corta (3 palabras o menos)
        # Esto evita que preguntas como "que es la CAE?" se queden atrapadas aquí
        palabras = pregunta_usuario.split()
        if len(palabras) <= 3 and historial:
            print("🤖 Pregunta corta detectada. Usando IA con memoria...")
            
            contexto_historial = ""
            for msg in historial[-4:]:
                rol = "Alumno" if msg["role"] == "user" else "Asistente"
                contexto_historial += f"{rol}: {msg['content']}\n"
                
            prompt = (
                f"Eres un asistente académico de la UPP. Basándote en esta conversación:\n{contexto_historial}\n\n"
                f"El alumno pregunta: '{pregunta_usuario}'. Responde de forma coherente usando el contexto de la conversación anterior. "
                f"Si no sabes la respuesta, sugiere contactar a Control Escolar."
            )
            
            try:
                respuesta_ia = self.cliente_ia.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="openai/gpt-oss-20b",
                    temperature=0.4,
                    max_tokens=300
                )
                return {
                    "respuesta": respuesta_ia.choices[0].message.content,
                    "similitud": 0.0,
                    "tema": "Respuesta con Memoria",
                    "fuente": "IA"
                }
            except Exception as e:
                print(f"❌ Error en memoria IA: {e}")
                # Si falla la memoria, en lugar de fallar todo, lo mandamos al RAG
                print("⚠️ La memoria falló. Redirigiendo al RAG...")
                # No retornamos nada aquí, dejamos que siga al paso 3

        # 3. Buscar en los documentos (RAG)
        res_doc = self._buscar_en_documentos(pregunta_usuario, historial)
        if res_doc:
            return res_doc
        
        # 4. Fallback final
        return {
            "respuesta": "No tengo información sobre eso. Te recomiendo contactar a Control Escolar o a tu Coordinación.",
            "similitud": 0.0,
            "tema": "Sin coincidencia",
            "fuente": "Ninguna"
        }