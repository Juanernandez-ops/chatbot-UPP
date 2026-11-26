import json
import chromadb
import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, util

load_dotenv() # <--- Esto carga la API Key del archivo .env

class MotorChatbot:
    def __init__(self, ruta_faq="data/faq.json", ruta_db="./chroma_db", umbral_faq=0.70, umbral_pdf=0.40):
        self.umbral_faq = umbral_faq
        self.umbral_pdf = umbral_pdf
        self.modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        # ⚠️ PEGA AQUÍ TU NUEVA API KEY DE GROQ (asegúrate de que no tenga espacios en blanco)
        self.cliente_ia = Groq(api_key=os.getenv("GROQ_API_KEY"))
        
        # 1. Cargar el JSON (Respuestas rápidas)
        self.faq = self._cargar_faq(ruta_faq)
        self.variantes = []
        self.respuestas = []
        self.temas = []
        self._construir_indice()
        
        # 2. Conectar con los documentos (Búsqueda profunda)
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

    def _buscar_en_documentos(self, pregunta):
        if not self.pdf_disponible:
            return None
            
        emb_pregunta = self.modelo.encode(pregunta)
        resultados = self.coleccion.query(query_embeddings=[emb_pregunta.tolist()], n_results=3)
        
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
                # --- MAGIA DE IA: GROQ SINTETIZA LA RESPUESTA ---
                print("🤖 Generando respuesta con IA...")
                prompt_sistema = "Eres el asistente académico virtual de la UPP. Responde la pregunta del alumno de forma amigable, clara y concisa, usando SOLO la información del siguiente texto del reglamento. No inventes nada y redacta la respuesta como si estuvieras hablando con el estudiante."
                prompt_usuario = f"Pregunta del alumno: {pregunta}\n\nTexto del reglamento:\n{mejor_documento}"
                
                try:
                    respuesta_ia = self.cliente_ia.chat.completions.create(
                        messages=[
                            {"role": "system", "content": prompt_sistema},
                            {"role": "user", "content": prompt_usuario}
                        ],
                        model="openai/gpt-oss-20b", # Modelo oficial de reemplazo en Groq, 
                        temperature=0.3,
                        max_tokens=500
                    )
                    texto_final = respuesta_ia.choices[0].message.content
                except Exception as e:
                    print(f"Error con Groq: {e}")
                    # En caso de error, mostramos el texto tal cual para no dejar al usuario sin respuesta
                    texto_final = mejor_documento 
                
                return {
                    "respuesta": texto_final,
                    "similitud": round(mejor_similitud, 3),
                    "tema": "Respuesta del Reglamento",
                    "fuente": "Reglamento Oficial"
                }
        return None

    def responder(self, pregunta_usuario):
        # 1. Buscar en el JSON (rápido)
        res_faq = self._buscar_en_faq(pregunta_usuario)
        if res_faq:
            return res_faq
        
        # 2. Buscar en los documentos (profundo + IA)
        res_doc = self._buscar_en_documentos(pregunta_usuario)
        if res_doc:
            return res_doc
        
        # 3. Fallback
        return {
            "respuesta": "No tengo información sobre eso. Te recomiendo contactar a Control Escolar o a tu Coordinación.",
            "similitud": 0.0,
            "tema": "Sin coincidencia",
            "fuente": "Ninguna"
        }