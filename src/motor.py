# src/motor.py
import json
import os
import re
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

load_dotenv()


class MotorChatbot:
    def __init__(
        self,
        ruta_faq="data/faq.json",
        ruta_db="./chroma_db",
        umbral_faq=0.80,
        umbral_pdf=0.46,
        top_k=6,
    ):
        self.umbral_faq = umbral_faq
        self.umbral_pdf = umbral_pdf
        self.top_k = top_k
        self.modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.api_key_configurada = bool(api_key)
        if not self.api_key_configurada:
            print("❌ ADVERTENCIA CRÍTICA: GEMINI_API_KEY no está configurada.")

        # v1beta es obligatorio para system_instruction en gemini-2.5-flash; timeout 25s
        self.cliente_ia = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=25000, api_version="v1beta"),
        )

        modelo_principal = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        modelo_respaldo = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip()

        if modelo_principal == "gemini-3.8-flash":
            print("⚠️ ADVERTENCIA: GEMINI_MODEL en entorno apunta a 'gemini-3.8-flash' (solo 20 req/día en Free Tier).")

        self.modelos_ia = list(dict.fromkeys([m for m in [modelo_principal, modelo_respaldo] if m]))
        self.modelos_agotados = set()

        self.faq = self._cargar_faq(ruta_faq)
        self.variantes = []
        self.respuestas = []
        self.temas = []
        self._construir_indice()

        self.chroma_space = "desconocido"
        print("🔍 Iniciando conexión con la base de datos...")
        try:
            ruta_absoluta_db = os.path.abspath(ruta_db)
            self.cliente = chromadb.PersistentClient(path=ruta_absoluta_db)
            self.coleccion = self.cliente.get_collection("reglamento_upp")
            self.chroma_space = (self.coleccion.metadata or {}).get("hnsw:space", "l2")
            print(
                f"✅ Base de datos conectada. Documentos disponibles: {self.coleccion.count()} "
                f"| espacio={self.chroma_space}"
            )
            if self.chroma_space != "cosine":
                print("⚠️ ADVERTENCIA: chroma_db no usa espacio 'cosine'. Ejecuta 'python ingesta.py' y sube chroma_db/.")
            self.pdf_disponible = True
        except Exception as e:
            print(f"❌ ERROR al conectar con la base: {e}")
            self.pdf_disponible = False

    def estado_salud(self):
        return {
            "status": "ok" if (self.pdf_disponible and self.api_key_configurada) else "degraded",
            "api_key_configurada": self.api_key_configurada,
            "modelos_configurados": self.modelos_ia,
            "modelos_agotados": sorted(self.modelos_agotados),
            "faq_variantes": len(self.variantes),
            "chroma_disponible": self.pdf_disponible,
            "chroma_docs": self.coleccion.count() if self.pdf_disponible else 0,
            "chroma_space": self.chroma_space,
            "umbral_faq": self.umbral_faq,
            "umbral_pdf": self.umbral_pdf,
            "top_k": self.top_k,
        }

    def _cargar_faq(self, ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)

    def _construir_indice(self):
        for item in self.faq:
            for variante in item["variantes"]:
                self.variantes.append(variante)
                self.respuestas.append(item["respuesta"])
                self.temas.append(item.get("categoria", "General"))
        self.embeddings = self.modelo.encode(
            self.variantes,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    def _buscar_en_faq(self, pregunta):
        emb = self.modelo.encode(
            pregunta,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        similitudes = util.cos_sim(emb, self.embeddings)[0]
        idx = similitudes.argmax().item()
        score = similitudes[idx].item()

        if score >= self.umbral_faq:
            return {
                "respuesta": self.respuestas[idx],
                "similitud": round(score, 3),
                "tema": self.temas[idx],
                "fuente": "FAQ Rápido",
                "modelo": "FAQ",
            }
        return None

    def _contextualizar_consulta(self, pregunta, historial):
        """Solo agrega la pregunta anterior cuando el mensaje actual es un seguimiento real."""
        if not historial:
            return pregunta

        p_clean = pregunta.strip()
        p_lower = p_clean.lower()
        palabras = p_clean.split()

        patron_seguimiento = re.compile(
            r"(?:^¿?\s*(?:y|entonces|pero|o sea)\b|"
            r"\b(?:eso|esto|esa|ese|esos|esas|ello|dicho|mismo|misma)\b|"
            r"\b(?:y si|pasa si|cuánto dura|cuanto dura)\b)"
        )
        es_seguimiento = (len(palabras) <= 4) or bool(patron_seguimiento.search(p_lower))
        if not es_seguimiento:
            return pregunta

        for msg in reversed(historial):
            if msg.get("role") == "user" and msg.get("content"):
                return f"{msg['content']} {pregunta}"
        return pregunta

    def _normalizar_jerga_academica(self, texto):
        """Traduce jerga estudiantil a términos del reglamento UPP sin alterar consultas fuera de dominio."""
        t = texto
        reemplazos = [
            (r"\bcuatris?\b", "cuatrimestre periodo escolar"),
            (r"\b(?:reprob[eé]|reprobe|tron[eé]|trone)\b", "reprobar"),
            (r"\b(?:todav[ií]a\s+la\s+libro|la\s+libro|me\s+corren|me\s+sacan)\b", "baja definitiva o regularización"),
            (r"\bprofe(?:s)?\b", "profesor"),
            (r"\bcalifs?\b", "calificaciones"),
        ]
        for patron, reemplazo in reemplazos:
            t = re.sub(patron, reemplazo, t, flags=re.IGNORECASE)

        t_lower = t.lower()

        # Traducir "paso / pasar" con calificación numérica (ej. "con 6.5 ya paso la materia")
        if re.search(r"\b(?:paso|pasar|pase|pasé|apruebo)\b", t_lower) and (
            re.search(r"\b\d+(?:\.\d+)?\b", t_lower)
            or re.search(r"\b(?:m[ií]nima|calificaci[oó]n|promedio)\b", t_lower)
        ):
            t += " calificación mínima aprobatoria escala de calificaciones"

        if re.search(r"\bmaterias?\b", t_lower) and "asignatura" not in t_lower:
            t += " asignatura"

        return t

    def _expandir_consulta_normativa(self, pregunta):
        """Agrega términos oficiales del reglamento UPP solo para refinar los fragmentos recuperados."""
        p = pregunta.lower()
        extras = []
        if any(k in p for k in ("oportunidad", "intento", "veces", "acreditar", "reprobar", "reprobé", "reprobe")):
            extras.append(
                "evaluación ordinaria primera segunda ocasión regularización uno dos evaluación especial baja definitiva"
            )
        if any(k in p for k in ("3 materias", "tres materias", "4 materias", "cuatro materias", "filtro", "reprobar")):
            extras.append("más de tres materias reprobadas filtro académico artículo 58 59 baja definitiva artículo 105")
        if any(k in p for k in ("extraordinari", "regulariz")):
            extras.append("evaluación de regularización uno dos artículo 70 71 72 73 74")
        if any(k in p for k in ("asistencia", "faltas", "derecho a evaluación", "derecho a examen")):
            extras.append("derecho evaluación ordinaria inscrito grupo artículo 68")
        if any(k in p for k in ("estadía", "estadia", "estancia")):
            extras.append(
                "CAPÍTULO III DE LAS ESTANCIAS Y ESTADÍAS ARTÍCULO 111 ARTÍCULO 112 ARTÍCULO 113 "
                "ciclo de formación área de vinculación memoria escrita"
            )
        if any(k in p for k in ("calificación mínima", "minima aprobatoria", "escala de calificaciones")):
            extras.append("CAPÍTULO IX DE LA ESCALA DE CALIFICACIONES ARTÍCULO 83 calificación mínima aprobatoria siete")
        return f"{pregunta} {' '.join(extras)}".strip() if extras else None

    def _consultar_chroma(self, texto_consulta, n_results):
        emb = self.modelo.encode(texto_consulta, normalize_embeddings=True)
        resultados = self.coleccion.query(
            query_embeddings=[emb.tolist()],
            n_results=n_results,
            include=["documents", "distances"],
        )
        docs = resultados.get("documents", [[]])[0]
        dists = resultados.get("distances", [[]])[0]

        candidatos = []
        for doc, dist in zip(docs, dists):
            if self.chroma_space == "cosine":
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
            else:
                emb_doc = self.modelo.encode(doc, normalize_embeddings=True)
                sim = float(util.cos_sim(emb, emb_doc).item())
            candidatos.append((sim, doc))
        return candidatos

    def _llamar_ia(self, prompt_sistema, prompt_usuario):
        """Llama a Gemini sin desperdiciar tokens en thinking, con respaldo automático."""
        ultimo_error = None
        for modelo_nombre in self.modelos_ia:
            if modelo_nombre in self.modelos_agotados:
                continue
            try:
                config_kwargs = {
                    "system_instruction": prompt_sistema,
                    "temperature": 0.1,
                    "max_output_tokens": 800,
                }
                if "2.5" in modelo_nombre:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

                respuesta = self.cliente_ia.models.generate_content(
                    model=modelo_nombre,
                    contents=prompt_usuario,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                if respuesta and respuesta.candidates:
                    motivo = getattr(respuesta.candidates[0], "finish_reason", None)
                    if motivo and "MAX_TOKENS" in str(motivo):
                        print(f"⚠️ Respuesta truncada por MAX_TOKENS en {modelo_nombre}.")
                if respuesta and respuesta.text:
                    return respuesta.text.strip(), modelo_nombre
            except Exception as e:
                ultimo_error = e
                msg = str(e)
                print(f"❌ Error con Gemini ({modelo_nombre}): {msg}")
                if "RESOURCE_EXHAUSTED" in msg and "PerDay" in msg:
                    print(f"⛔ Marcando {modelo_nombre} como agotado por el resto del día.")
                    self.modelos_agotados.add(modelo_nombre)

        raise ultimo_error if ultimo_error else RuntimeError("No hay modelos de Gemini disponibles")

    def _buscar_en_documentos(self, pregunta, historial):
        if not self.pdf_disponible:
            return None

        consulta_ctx = self._contextualizar_consulta(pregunta, historial)
        consulta_busqueda = self._normalizar_jerga_academica(consulta_ctx)

        candidatos_base = self._consultar_chroma(consulta_busqueda, n_results=10)
        if not candidatos_base:
            return None

        candidatos_base.sort(key=lambda x: x[0], reverse=True)
        mejor_similitud, mejor_documento = candidatos_base[0]

        # El filtro de umbral se evalúa antes de la expansión normativa
        if mejor_similitud < self.umbral_pdf:
            return None

        # Penalizar definiciones del [GLOSARIO] para priorizar artículos reales y políticas de tutorías
        puntajes = {}
        for sim, doc in candidatos_base:
            es_glosario = "[GLOSARIO]" in doc and "ARTÍCULO" not in doc
            puntajes[doc] = max(puntajes.get(doc, 0.0), sim - (0.14 if es_glosario else 0.0))

        consulta_expandida = self._expandir_consulta_normativa(consulta_busqueda)
        if consulta_expandida:
            for sim, doc in self._consultar_chroma(consulta_expandida, n_results=6):
                es_glosario = "[GLOSARIO]" in doc and "ARTÍCULO" not in doc
                puntajes[doc] = max(puntajes.get(doc, 0.0), sim - (0.14 if es_glosario else 0.0))

        ordenados = sorted(puntajes.items(), key=lambda x: x[1], reverse=True)
        fragmentos_relevantes = [
            doc for doc, score in ordenados if score >= (self.umbral_pdf - 0.08)
        ][: self.top_k]
        if not fragmentos_relevantes:
            fragmentos_relevantes = [mejor_documento]

        contexto_reglamento = "\n\n---\n\n".join(fragmentos_relevantes)

        print(f"🤖 Generando respuesta con IA (RAG top-{len(fragmentos_relevantes)}, sim={mejor_similitud:.3f})...")

        prompt_sistema = (
            "Eres el asistente académico oficial de la Universidad Politécnica de Pachuca (UPP). "
            "Responde de forma clara, completa y amigable usando EXCLUSIVAMENTE los fragmentos del reglamento proporcionados. "
            "Cita el artículo o política cuando aparezca en el texto. "
            "Si la pregunta incluye una premisa o cifra incorrecta (por ejemplo, una calificación aprobatoria equivocada), corrígela con claridad usando el reglamento. "
            "Si el reglamento cubre solo parte de la consulta, explica lo que sí establece citando los artículos y sugiere acudir a Control Escolar, Vinculación o Coordinación Académica para el resto. "
            "Si la pregunta es sobre otra universidad, datos personales del SIIUPP o no tiene relación con los fragmentos, "
            "indica amablemente que no cuentas con esa información en el reglamento vigente y sugiere acudir a Control Escolar o a la Coordinación Académica. "
            "Nunca inventes datos, cifras ni artículos."
        )

        contexto_historial = ""
        for msg in (historial or [])[-4:]:
            rol = "Alumno" if msg.get("role") == "user" else "Asistente"
            contexto_historial += f"{rol}: {msg.get('content', '')}\n"

        prompt_usuario = (
            f"Historial reciente:\n{contexto_historial or 'Sin historial previo.'}\n\n"
            f"Fragmentos oficiales de la UPP:\n{contexto_reglamento}\n\n"
            f"Pregunta actual del alumno: {pregunta}"
        )

        try:
            texto_final, modelo_usado = self._llamar_ia(prompt_sistema, prompt_usuario)
            print(f"✅ Respuesta generada con {modelo_usado}")
            return {
                "respuesta": texto_final,
                "similitud": round(mejor_similitud, 3),
                "tema": "Respuesta Inteligente",
                "fuente": "Reglamento Oficial",
                "modelo": modelo_usado,
            }
        except Exception:
            print("⚠️ IA falló en todos los modelos. Usando Plan B (texto crudo)...")
            if len(mejor_documento) > 1400:
                corte = mejor_documento[:1400].rsplit("\n", 1)[0]
                texto_respaldo = (corte if corte else mejor_documento[:1400]) + "\n..."
            else:
                texto_respaldo = mejor_documento
            return {
                "respuesta": f"**Información encontrada en el reglamento:**\n\n{texto_respaldo}",
                "similitud": round(mejor_similitud, 3),
                "tema": "Reglamento (Texto Directo)",
                "fuente": "Reglamento Oficial",
                "modelo": "Plan B",
            }
            
    def responder(self, pregunta_usuario, historial=None):
        historial = historial or []

        # 1. FAQ rápido
        res_faq = self._buscar_en_faq(pregunta_usuario)
        if res_faq:
            return res_faq

        # 2. RAG sobre reglamento y documentos de tutorías
        res_doc = self._buscar_en_documentos(pregunta_usuario, historial)
        if res_doc:
            return res_doc

        # 3. Fuera de dominio / sin coincidencia
        return {
            "respuesta": (
                "No encontré información específica sobre esa consulta en el reglamento vigente. "
                "Te recomiendo contactar a Control Escolar o a tu Coordinación Académica."
            ),
            "similitud": 0.0,
            "tema": "Sin coincidencia",
            "fuente": "Ninguna",
            "modelo": "N/A",
        }