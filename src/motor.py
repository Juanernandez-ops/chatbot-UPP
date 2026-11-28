import json
import os
import re
import numpy as np
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

load_dotenv()


class MotorChatbot:
    def __init__(self, ruta_faq="data/faq.json", ruta_db="./chroma_db", umbral_faq=0.80, umbral_pdf=0.42, top_k=4):
        self.umbral_faq = umbral_faq
        self.umbral_pdf = umbral_pdf
        self.top_k = top_k
        self.modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        # Cliente de Google Gemini con timeout estricto (12 segundos) para evitar hilos bloqueados
        self.cliente_ia = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY"),
            http_options=types.HttpOptions(timeout=12000),
        )

        # Cadena de modelos: principal + respaldo ante picos 503/429
        modelo_principal = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        modelo_respaldo = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")
        self.modelos_ia = [modelo_principal]
        if modelo_respaldo and modelo_respaldo != modelo_principal:
            self.modelos_ia.append(modelo_respaldo)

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
                "fuente": "FAQ Rápido",
            }
        return None

    def _llamar_ia(self, prompt_sistema, prompt_usuario):
        """Llama a Gemini con temperatura baja y respaldo automático ante errores 503/timeout."""
        ultimo_error = None
        for modelo_nombre in self.modelos_ia:
            try:
                respuesta = self.cliente_ia.models.generate_content(
                    model=modelo_nombre,
                    contents=prompt_usuario,
                    config=types.GenerateContentConfig(
                        system_instruction=prompt_sistema,
                        temperature=0.1,
                        max_output_tokens=450,
                    ),
                )
                if respuesta and respuesta.text:
                    return respuesta.text.strip()
            except Exception as e:
                ultimo_error = e
                print(f"❌ Error con Gemini ({modelo_nombre}): {e}")
        raise ultimo_error if ultimo_error else RuntimeError("Sin respuesta de Gemini")

    def _formatear_historial(self, historial):
        contexto = ""
        for msg in historial[-4:]:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                rol = "Alumno" if msg["role"] == "user" else "Asistente"
                contexto += f"{rol}: {msg['content']}\n"
        return contexto

    def _obtener_ultima_pregunta_usuario(self, historial):
        for msg in reversed(historial):
            if isinstance(msg, dict) and msg.get("role") == "user" and msg.get("content"):
                return str(msg["content"]).strip()
        return ""

    def _limpiar_fragmento_crudo(self, texto, max_chars=750):
        """Evita mostrar palabras cortadas al inicio en el Plan B."""
        limpio = texto.strip()
        # Si empieza con minúscula (cortado a mitad de palabra/frase), salta a la siguiente oración o artículo
        if limpio and limpio[0].islower():
            coincidencia = re.search(r"(?:\n+|\.\s+)(?=[A-ZÁÉÍÓÚÑ0-9])", limpio)
            if coincidencia and coincidencia.end() < len(limpio) - 80:
                limpio = limpio[coincidencia.end():].strip()
        if len(limpio) > max_chars:
            limpio = limpio[:max_chars].rsplit(" ", 1)[0] + "..."
        return limpio

    def _buscar_en_documentos(self, pregunta, historial):
        if not self.pdf_disponible:
            return None

        # Si es un seguimiento corto con historial previo, contextualiza la búsqueda vectorial
        consulta_busqueda = pregunta
        es_seguimiento = len(historial) >= 2 and len(pregunta.split()) <= 8
        if es_seguimiento:
            ultima_pregunta = self._obtener_ultima_pregunta_usuario(historial)
            if ultima_pregunta:
                consulta_busqueda = f"{ultima_pregunta} {pregunta}"

        emb_pregunta = np.asarray(self.modelo.encode(consulta_busqueda), dtype=np.float32)
        resultados = self.coleccion.query(
            query_embeddings=[emb_pregunta.tolist()],
            n_results=self.top_k,
            include=["documents", "embeddings"],
        )

        if resultados and resultados.get("documents") and resultados["documents"][0]:
            fragmentos = resultados["documents"][0]
            embeddings_guardados = (
                resultados["embeddings"][0]
                if resultados.get("embeddings") and resultados["embeddings"][0] is not None
                else None
            )

            mejor_similitud = 0.0
            mejor_documento = None

            for i, doc in enumerate(fragmentos):
                if embeddings_guardados is not None and i < len(embeddings_guardados):
                    emb_doc = np.asarray(embeddings_guardados[i], dtype=np.float32)
                else:
                    emb_doc = np.asarray(self.modelo.encode(doc), dtype=np.float32)

                similitud = util.cos_sim(emb_pregunta, emb_doc).item()
                if similitud > mejor_similitud:
                    mejor_similitud = similitud
                    mejor_documento = doc

            if mejor_similitud >= self.umbral_pdf:
                print(f"🤖 Generando respuesta con IA (RAG top-{len(fragmentos)}, sim={mejor_similitud:.3f})...")

                prompt_sistema = (
                    "Eres el asistente académico virtual de la Universidad Politécnica de Pachuca (UPP). "
                    "Responde la pregunta del alumno de forma clara, amigable y concisa usando EXCLUSIVAMENTE "
                    "los fragmentos del reglamento oficial que se te proporcionan. "
                    "Si el texto recuperado menciona el Artículo o Capítulo correspondiente, cítalo en tu respuesta. "
                    "No inventes reglas, fechas, sanciones ni excepciones. Si los fragmentos no contienen la respuesta "
                    "exacta a la consulta, dilo con honestidad y sugiere acudir a Control Escolar o a su tutor académico."
                )

                contexto_historial = self._formatear_historial(historial)
                contexto_reglamento = "\n\n---\n\n".join(fragmentos)

                prompt_usuario = (
                    f"Historial previo:\n{contexto_historial or 'Sin historial previo.'}\n\n"
                    f"Fragmentos del reglamento oficial:\n{contexto_reglamento}\n\n"
                    f"Pregunta actual del alumno: {pregunta}"
                )

                try:
                    texto_final = self._llamar_ia(prompt_sistema, prompt_usuario)
                    return {
                        "respuesta": texto_final,
                        "similitud": round(mejor_similitud, 3),
                        "tema": "Respuesta Inteligente",
                        "fuente": "Reglamento Oficial",
                    }
                except Exception:
                    print("⚠️ IA falló en todos los modelos. Usando Plan B (texto crudo)...")
                    texto_respaldo = self._limpiar_fragmento_crudo(mejor_documento)
                    return {
                        "respuesta": f"**Información encontrada en el reglamento:**\n\n{texto_respaldo}",
                        "similitud": round(mejor_similitud, 3),
                        "tema": "Reglamento (Texto Directo)",
                        "fuente": "Reglamento Oficial",
                    }
        return None

    def _responder_con_memoria(self, pregunta_usuario, historial):
        print("🤖 Pregunta de seguimiento detectada. Usando IA con memoria...")
        contexto_historial = self._formatear_historial(historial)

        prompt_sistema = (
            "Eres el asistente académico virtual de la UPP. Responde únicamente con base en la conversación previa "
            "para aclarar o continuar el tema tratado. No inventes artículos, fechas ni procedimientos; si falta "
            "información oficial, sugiere contactar a Control Escolar o a la Coordinación Académica."
        )
        prompt_usuario = (
            f"Conversación previa:\n{contexto_historial}\n\n"
            f"Seguimiento del alumno: '{pregunta_usuario}'"
        )

        try:
            texto_final = self._llamar_ia(prompt_sistema, prompt_usuario)
            return {
                "respuesta": texto_final,
                "similitud": 0.0,
                "tema": "Respuesta con Memoria",
                "fuente": "IA",
            }
        except Exception as e:
            print(f"❌ Error en memoria IA: {e}")
            return None

    def responder(self, pregunta_usuario, historial=None):
        if historial is None:
            historial = []

        # Nivel 1: Matching semántico directo en FAQ curado
        res_faq = self._buscar_en_faq(pregunta_usuario)
        if res_faq:
            return res_faq

        # Nivel 2: Recuperación semántica RAG (top-k = 4) sobre el reglamento oficial
        res_doc = self._buscar_en_documentos(pregunta_usuario, historial)
        if res_doc:
            return res_doc

        # Nivel 3: Seguimiento conversacional con historial previo completo
        palabras = pregunta_usuario.split()
        if len(palabras) <= 8 and len(historial) >= 2:
            res_mem = self._responder_con_memoria(pregunta_usuario, historial)
            if res_mem:
                return res_mem

        # Nivel 4: Fallback institucional seguro
        return {
            "respuesta": "No encontré información específica sobre esa consulta en el reglamento vigente. Te recomiendo contactar a Control Escolar o a tu Coordinación Académica.",
            "similitud": 0.0,
            "tema": "Sin coincidencia",
            "fuente": "Ninguna",
        }