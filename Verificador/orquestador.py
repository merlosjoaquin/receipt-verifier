import os
import json
import re
from datetime import datetime
from flask import Flask, request, render_template, jsonify
from PIL import Image
import numpy as np
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

BASE_DIR = os.path.dirname(__file__)
PLATAFORMAS_DIR = os.path.join(BASE_DIR, "plataformas")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

app = Flask(__name__)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Utilidades ---

def cargar_config(plataforma):
    ruta = os.path.join(PLATAFORMAS_DIR, plataforma, "config.json")
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def obtener_plataformas():
    resultado = []
    for nombre in os.listdir(PLATAFORMAS_DIR):
        config_path = os.path.join(PLATAFORMAS_DIR, nombre, "config.json")
        if os.path.isfile(config_path):
            resultado.append(nombre)
    return resultado


def normalizar(texto):
    return re.sub(r"\s+", " ", texto.strip().lower())


def comparar_monto(valor_esperado, texto_ocr):
    """Compara montos numéricamente: 10000 == 10000.00 == 10.000,00"""
    def extraer_numero(s):
        s = s.replace("$", "").replace(" ", "").strip()
        # Formato argentino: 10.000,00 -> 10000.00
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        else:
            s = s.replace(".", "", s.count(".") - 1) if s.count(".") > 1 else s
        try:
            return float(s)
        except ValueError:
            return None

    monto_esperado = extraer_numero(valor_esperado)
    if monto_esperado is None:
        return False

    # Buscar todos los números con formato moneda en el texto OCR
    candidatos = re.findall(r"\$?\s*[\d.,]+", texto_ocr)
    for candidato in candidatos:
        monto_ocr = extraer_numero(candidato)
        if monto_ocr is not None and abs(monto_ocr - monto_esperado) < 0.01:
            return True
    return False


def comparar_nombre(valor_esperado, texto_ocr):
    """Compara nombres: todas las palabras del input deben estar en el OCR.
    'Joaquín Merlos' matchea con 'Joaquín Emanuel Merlos'."""
    palabras = normalizar(valor_esperado).split()
    texto_norm = normalizar(texto_ocr)
    return all(palabra in texto_norm for palabra in palabras)


def comparar_monto_exacto(valor_esperado, texto_ocr):
    """Comparación numérica exacta: 30 == 30.00, pero 30 != 30.01"""
    def extraer_numero(s):
        s = s.replace("$", "").replace(" ", "").strip()
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        else:
            s = s.replace(".", "", s.count(".") - 1) if s.count(".") > 1 else s
        try:
            return float(s)
        except ValueError:
            return None

    monto_esperado = extraer_numero(valor_esperado)
    if monto_esperado is None:
        return False

    candidatos = re.findall(r"\$?\s*[\d.,]+", texto_ocr)
    for candidato in candidatos:
        monto_ocr = extraer_numero(candidato)
        if monto_ocr is not None and monto_ocr == monto_esperado:
            return True
    return False


def comparar_campo(campo, valor, texto_ocr, plataforma=None):
    """Selecciona la estrategia de comparación según el tipo de campo y plataforma."""
    if campo == "monto":
        return comparar_monto(valor, texto_ocr)
    elif campo == "cantidad_enviada":
        return comparar_monto_exacto(valor, texto_ocr)
    elif campo == "titular":
        return comparar_nombre(valor, texto_ocr)
    else:
        return normalizar(valor) in normalizar(texto_ocr)


def extraer_texto_imagen(ruta):
    imagen = Image.open(ruta)
    return pytesseract.image_to_string(imagen, lang="spa")


def extraer_texto_pdf(ruta):
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(ruta)
        texto = ""
        for pagina in doc:
            texto += pagina.get_text()
        doc.close()
        return texto
    except ImportError:
        return ""


def extraer_texto(ruta):
    ext = os.path.splitext(ruta)[1].lower()
    if ext == ".pdf":
        return extraer_texto_pdf(ruta)
    return extraer_texto_imagen(ruta)


# --- Detección por regiones de color ---

def detectar_regiones_color(imagen_referencia_path, config):
    """Analiza la imagen de referencia y detecta las bounding boxes de cada color resaltado.
    Retorna un dict: nombre_campo -> (x1, y1, x2, y2) en porcentajes relativos."""
    img = Image.open(imagen_referencia_path).convert("RGB")
    data = np.array(img)
    h, w = data.shape[:2]
    regiones = {}

    for campo in config["campos"]:
        if not campo.get("color_rgb_min") or not campo.get("color_rgb_max"):
            continue

        lo = np.array(campo["color_rgb_min"])
        hi = np.array(campo["color_rgb_max"])
        mask = np.all((data >= lo) & (data <= hi), axis=2)
        ys, xs = np.where(mask)

        if len(ys) < 10:
            continue

        # Si hay dos campos con el mismo color (celeste), separar por posición
        posicion = campo.get("posicion_color")
        if posicion:
            mitad_y = h // 2
            if posicion == "superior":
                filtro = ys < mitad_y
            else:
                filtro = ys >= mitad_y
            ys = ys[filtro]
            xs = xs[filtro]
            if len(ys) < 10:
                continue

        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())

        # Guardar como porcentajes relativos
        regiones[campo["nombre"]] = {
            "y1_pct": y1 / h,
            "y2_pct": y2 / h,
            "x1_pct": x1 / w,
            "x2_pct": x2 / w,
        }

    return regiones


def extraer_texto_region(imagen_path, region_pct, padding=0.02):
    """Extrae texto OCR de una región específica de la imagen.
    region_pct es un dict con y1_pct, y2_pct, x1_pct, x2_pct."""
    img = Image.open(imagen_path).convert("RGB")
    w, h = img.size

    x1 = max(0, int((region_pct["x1_pct"] - padding) * w))
    y1 = max(0, int((region_pct["y1_pct"] - padding) * h))
    x2 = min(w, int((region_pct["x2_pct"] + padding) * w))
    y2 = min(h, int((region_pct["y2_pct"] + padding) * h))

    recorte = img.crop((x1, y1, x2, y2))
    texto = pytesseract.image_to_string(recorte, lang="spa")
    return texto.strip()


# --- Detección automática de plataforma ---

KEYWORDS_PLATAFORMA = {
    "MERCADOPAGO": ["mercado pago", "mercadopago", "comprobante de transferencia", "cvu:", "cuit/cuil"],
    "SKRILL": ["skrill", "de skrill a skrill"],
    "PIX": ["pix", "chave pix", "comprovante pix", "banco central do brasil"],
    "NEQUI": ["nequi", "movimiento nequi"],
    "UALA": ["ualá", "uala"],
    "WISE_USD": ["wise", "usd", "united states dollar"],
    "WISE_EUR": ["wise", "eur", "euro"],
    "TRANSFERENCIA_EUROS": ["transferencia", "sepa", "iban", "swift", "eur"],
    "VOLET": ["volet"],
    "PAYONEER": ["payoneer"],
    "PAYPAL": ["paypal"],
    "ZINLI": ["zinli"],
    "PAGO_MOVIL": ["pago móvil", "pago movil"],
    "NETELLER": ["neteller"],
}


def detectar_plataforma(texto_ocr):
    """Detecta la plataforma analizando palabras clave en el texto OCR."""
    texto = texto_ocr.lower()
    puntuacion = {}
    for plataforma, keywords in KEYWORDS_PLATAFORMA.items():
        score = sum(1 for kw in keywords if kw in texto)
        if score > 0:
            puntuacion[plataforma] = score

    if not puntuacion:
        return None

    # Resolver ambigüedad WISE_USD vs WISE_EUR
    if "WISE_USD" in puntuacion and "WISE_EUR" in puntuacion:
        if "usd" in texto or "dollar" in texto:
            del puntuacion["WISE_EUR"]
        elif "eur" in texto or "euro" in texto:
            del puntuacion["WISE_USD"]

    return max(puntuacion, key=puntuacion.get)


# --- Sub-agentes ---

def subagente_skrill(texto_ocr, datos_destinatario, imagenes_paths=None):
    """Verifica campos solicitados: titular, correo, monto, estado.
    Verificaciones automáticas: tipo_movimiento, id_transaccion."""
    resultados = []
    aprobado = True

    # Campos solicitados al usuario
    for campo in ["titular", "correo", "monto", "estado"]:
        valor = datos_destinatario.get(campo, "").strip()
        if not valor:
            resultados.append({
                "campo": campo,
                "estado": "rechazado",
                "detalle": "Campo obligatorio no proporcionado"
            })
            aprobado = False
            continue

        # Estado: si es "rechazada", desaprobar
        if campo == "estado" and normalizar(valor) == "rechazada":
            resultados.append({
                "campo": campo,
                "estado": "rechazado",
                "detalle": "El estado de la transacción es 'Rechazada'"
            })
            aprobado = False
            continue

        if comparar_campo(campo, valor, texto_ocr):
            resultados.append({
                "campo": campo,
                "estado": "aprobado",
                "detalle": f"'{valor}' encontrado en el comprobante"
            })
        else:
            resultados.append({
                "campo": campo,
                "estado": "rechazado",
                "detalle": f"'{valor}' NO encontrado en el comprobante"
            })
            aprobado = False

    # Verificación automática: tipo_movimiento (debe tener - o +)
    tiene_signo = bool(re.search(r"[-−]\s*\$\s*[\d.,]+", texto_ocr)) or \
                  bool(re.search(r"\+\s*\$\s*[\d.,]+", texto_ocr))
    if tiene_signo:
        tipo = "emitido" if re.search(r"[-−]\s*\$\s*[\d.,]+", texto_ocr) else "recibido"
        resultados.append({
            "campo": "tipo_movimiento",
            "estado": "aprobado",
            "detalle": f"Tipo detectado: {tipo}"
        })
    else:
        resultados.append({
            "campo": "tipo_movimiento",
            "estado": "rechazado",
            "detalle": "No se detectó símbolo -/+ en el monto"
        })
        aprobado = False

    # Verificación automática: id_transaccion (debe existir texto numérico)
    if re.search(r"id\s*de\s*transacci[oó]n", texto_ocr, re.IGNORECASE):
        resultados.append({
            "campo": "id_transaccion",
            "estado": "aprobado",
            "detalle": "ID de transacción detectado"
        })
    else:
        resultados.append({
            "campo": "id_transaccion",
            "estado": "rechazado",
            "detalle": "No se detectó ID de transacción"
        })
        aprobado = False

    return aprobado, resultados


def subagente_mercadopago(texto_ocr, datos_destinatario, imagenes_paths=None):
    """Verifica campos usando detección por regiones de color.
    1. Analiza mp1.png para obtener las regiones de cada color
    2. Aplica esas regiones al comprobante recibido
    3. Extrae OCR de cada región y compara con los datos proporcionados."""
    resultados = []
    aprobado = True

    # Cargar config y detectar regiones en imagen de referencia
    config = cargar_config("MERCADOPAGO")
    ref_path = os.path.join(PLATAFORMAS_DIR, "MERCADOPAGO", config["imagen_referencia"])
    regiones = detectar_regiones_color(ref_path, config)

    # Imagen del comprobante a verificar
    imagen_comprobante = imagenes_paths[0] if imagenes_paths else None

    # Campos obligatorios con verificación posicional
    for campo in ["titular", "cbu_cvu", "dni", "monto"]:
        valor = datos_destinatario.get(campo, "").strip()
        if not valor:
            resultados.append({
                "campo": campo,
                "estado": "rechazado",
                "detalle": "Campo obligatorio no proporcionado"
            })
            aprobado = False
            continue

        # Si hay región detectada e imagen, verificar en la posición exacta
        if campo in regiones and imagen_comprobante:
            texto_region = extraer_texto_region(imagen_comprobante, regiones[campo])
            encontrado = comparar_campo(campo, valor, texto_region)
            if encontrado:
                resultados.append({
                    "campo": campo,
                    "estado": "aprobado",
                    "detalle": f"'{valor}' encontrado en región {campo} del comprobante"
                })
            else:
                resultados.append({
                    "campo": campo,
                    "estado": "rechazado",
                    "detalle": f"'{valor}' NO encontrado en región {campo}. OCR región: '{texto_region[:80]}'"
                })
                aprobado = False
        else:
            # Fallback: buscar en todo el texto
            if comparar_campo(campo, valor, texto_ocr):
                resultados.append({
                    "campo": campo,
                    "estado": "aprobado",
                    "detalle": f"'{valor}' encontrado en el comprobante (búsqueda global)"
                })
            else:
                resultados.append({
                    "campo": campo,
                    "estado": "rechazado",
                    "detalle": f"'{valor}' NO encontrado en el comprobante"
                })
                aprobado = False

    # Campo opcional: alias (sin región de color, búsqueda global)
    alias = datos_destinatario.get("alias", "").strip()
    if alias:
        if comparar_campo("alias", alias, texto_ocr):
            resultados.append({
                "campo": "alias",
                "estado": "aprobado",
                "detalle": f"'{alias}' encontrado en el comprobante"
            })
        else:
            resultados.append({
                "campo": "alias",
                "estado": "rechazado",
                "detalle": f"'{alias}' NO encontrado en el comprobante"
            })
            aprobado = False
    else:
        resultados.append({
            "campo": "alias",
            "estado": "omitido",
            "detalle": "Campo opcional no proporcionado"
        })

    # Verificación automática: estado (fecha en región celeste superior)
    meses = {
        "enero": 1, "febrero": 2, "marzo": 3, "abril": 4,
        "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
        "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12
    }
    texto_fecha = texto_ocr
    if "estado" in regiones and imagen_comprobante:
        texto_fecha = extraer_texto_region(imagen_comprobante, regiones["estado"])

    fecha_valida = False
    patrones = [
        r"(\d{1,2})\s+de\s+(\w+)\s+de\s+(\d{4})",
        r"(\d{1,2})/(\d{1,2})/(\d{4})",
        r"(\d{1,2})-(\d{1,2})-(\d{4})",
    ]
    for patron in patrones:
        match = re.search(patron, texto_fecha.lower())
        if match:
            g = match.groups()
            try:
                dia = int(g[0])
                if g[1] in meses:
                    mes = meses[g[1]]
                else:
                    mes = int(g[1])
                anio = int(g[2])
                fecha = datetime(anio, mes, dia)
                if fecha <= datetime.now():
                    fecha_valida = True
                break
            except (ValueError, KeyError):
                continue

    if fecha_valida:
        resultados.append({
            "campo": "estado",
            "estado": "aprobado",
            "detalle": "Fecha de emisión válida detectada en región celeste (no futura)"
        })
    else:
        resultados.append({
            "campo": "estado",
            "estado": "rechazado",
            "detalle": "No se detectó fecha válida o es una fecha futura/programada"
        })
        aprobado = False

    # Verificación automática: numero_operacion (región celeste inferior)
    texto_numop = texto_ocr
    if "numero_operacion" in regiones and imagen_comprobante:
        texto_numop = extraer_texto_region(imagen_comprobante, regiones["numero_operacion"])

    if texto_numop.strip() and re.search(r"\d{5,}", texto_numop):
        resultados.append({
            "campo": "numero_operacion",
            "estado": "aprobado",
            "detalle": f"Número de operación detectado en región celeste: '{texto_numop.strip()[:30]}'"
        })
    else:
        resultados.append({
            "campo": "numero_operacion",
            "estado": "rechazado",
            "detalle": "No se detectó número de operación en la región celeste inferior"
        })
        aprobado = False

    return aprobado, resultados


SUBAGENTES = {
    "SKRILL": subagente_skrill,
    "MERCADOPAGO": subagente_mercadopago,
}


# --- Orquestador ---

def orquestar(plataforma, imagenes_paths, destinatarios):
    """Recibe plataforma, lista de rutas de imágenes y lista de destinatarios.
    Cada destinatario es un dict con sus datos.
    Retorna resultado por destinatario."""
    subagente = SUBAGENTES.get(plataforma)
    if not subagente:
        return {"error": f"Plataforma '{plataforma}' no soportada"}

    # Extraer texto de todas las imágenes
    textos = []
    for ruta in imagenes_paths:
        textos.append(extraer_texto(ruta))
    texto_completo = "\n".join(textos)

    resultados_globales = []
    for i, dest in enumerate(destinatarios):
        aprobado, resultados = subagente(texto_completo, dest, imagenes_paths=imagenes_paths)
        resultados_globales.append({
            "destinatario": i + 1,
            "datos_ingresados": dest,
            "aprobado": aprobado,
            "detalle_campos": resultados,
        })

    return {
        "plataforma": plataforma,
        "total_imagenes": len(imagenes_paths),
        "total_destinatarios": len(destinatarios),
        "resultados": resultados_globales,
    }


# --- Rutas Flask ---

@app.route("/")
def index():
    plataformas = obtener_plataformas()
    configs = {}
    for p in plataformas:
        configs[p] = cargar_config(p)
    return render_template("index.html", plataformas=plataformas, configs=configs)


def guardar_imagenes(archivos):
    """Guarda archivos subidos y retorna sus rutas."""
    rutas = []
    for archivo in archivos:
        ext = os.path.splitext(archivo.filename)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".pdf"):
            continue
        ruta = os.path.join(UPLOAD_DIR, archivo.filename)
        archivo.save(ruta)
        rutas.append(ruta)
    return rutas


def limpiar_imagenes(rutas):
    for ruta in rutas:
        try:
            os.remove(ruta)
        except OSError:
            pass


@app.route("/detectar", methods=["POST"])
def detectar():
    """Recibe imágenes, extrae texto OCR y detecta la plataforma automáticamente."""
    archivos = request.files.getlist("imagenes")
    if not archivos:
        return jsonify({"error": "No se subieron imágenes"}), 400

    rutas = guardar_imagenes(archivos)
    if not rutas:
        return jsonify({"error": "No se subieron archivos válidos"}), 400

    textos = []
    for ruta in rutas:
        textos.append(extraer_texto(ruta))
    texto_completo = "\n".join(textos)

    plataforma = detectar_plataforma(texto_completo)

    limpiar_imagenes(rutas)

    if not plataforma:
        return jsonify({"plataforma": None, "mensaje": "No se pudo identificar la plataforma"})

    return jsonify({"plataforma": plataforma, "texto_ocr": texto_completo})


@app.route("/verificar", methods=["POST"])
def verificar():
    archivos = request.files.getlist("imagenes")
    if not archivos:
        return jsonify({"error": "No se subieron imágenes"}), 400

    rutas = guardar_imagenes(archivos)
    if not rutas:
        return jsonify({"error": "No se subieron archivos válidos (JPG, PNG o PDF)"}), 400

    # Extraer texto para detección automática
    textos = []
    for ruta in rutas:
        textos.append(extraer_texto(ruta))
    texto_completo = "\n".join(textos)

    # Detectar plataforma automáticamente o usar la proporcionada
    plataforma = request.form.get("plataforma") or detectar_plataforma(texto_completo)
    if not plataforma:
        limpiar_imagenes(rutas)
        return jsonify({"error": "No se pudo identificar la plataforma del comprobante"}), 400

    # Parsear destinatarios del formulario
    destinatarios = []
    i = 0
    while True:
        prefix = f"dest_{i}_"
        tiene_datos = any(k.startswith(prefix) for k in request.form)
        if not tiene_datos:
            break
        dest = {}
        for key in request.form:
            if key.startswith(prefix):
                campo = key[len(prefix):]
                valor = request.form[key].strip()
                if valor:
                    dest[campo] = valor
        if dest:
            destinatarios.append(dest)
        i += 1

    if not destinatarios:
        limpiar_imagenes(rutas)
        return jsonify({"error": "No se proporcionaron destinatarios"}), 400

    resultado = orquestar(plataforma, rutas, destinatarios)

    limpiar_imagenes(rutas)

    return jsonify(resultado)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
