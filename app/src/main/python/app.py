"""Separador PSD: personaje sin fondo -> pocas capas -> PSD. Todo corre en esta PC."""
import base64, io, json, logging, os, re, sys, threading, time, traceback
import cv2, numpy as np
from werkzeug.exceptions import HTTPException
from flask import Flask, request, jsonify, send_from_directory, g
from werkzeug.local import LocalProxy
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api import numpy_io
from psd_tools.constants import BlendMode
from nucleo import Personaje, solo_tinta, trazado
import chroma, colores, hoja, sombras

AQUI = os.environ["SEPARADOR_AQUI"]   # paginas copiadas al almacenamiento del telefono
SALIDA = os.environ.get("SEPARADOR_SALIDA") or os.path.join(AQUI, "Salida")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
sesiones, candado, turno = {}, threading.Lock(), threading.Lock()   # cada ventana trabaja con su propio personaje
E = LocalProxy(lambda: g.sesion)


def b64(im):
    b = io.BytesIO(); im.save(b, "PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def guardar_psd(psd, capas, ruta):
    """Guarda usando nuestra vista previa; la de la libreria tarda muchisimo."""
    W, H = psd.size
    color, alfa = np.ones((H, W, 3), np.float32), np.zeros((H, W, 1), np.float32)
    for im, x, y, som in capas:
        v = np.asarray(im, np.float32) / 255; z = (slice(y, y + im.height), slice(x, x + im.width)); a = v[..., 3:]
        if som is not None: v[..., :3] *= 1 - som[z][..., None]
        color[z] = v[..., :3] * a + color[z] * (1 - a)
        alfa[z] = a + alfa[z] * (1 - a)
    def previa():
        psd._record.image_data.set_data(numpy_io.encode_image_data(psd, color, alfa), psd._record.header)
    psd._update_preview = previa
    psd.save(ruta)


class Aviso(Exception): pass


@app.errorhandler(Exception)
def falla(e):
    if isinstance(e, HTTPException): return e
    if not isinstance(e, Aviso):
        with open(os.path.join(AQUI, "errores.txt"), "a", encoding="utf8") as f: f.write(time.strftime("%d/%m/%Y %H:%M\n") + traceback.format_exc() + "\n")
    return jsonify(error=str(e) if isinstance(e, Aviso) else "Algo fallo: %s" % e), 400


@app.before_request
def solo_local():
    # que ninguna pagina web abierta en el navegador pueda mandar ordenes
    if request.host.split(":")[0] != "127.0.0.1" or request.headers.get("Origin", "http://" + request.host) != "http://" + request.host:
        return "no", 403
    if request.method == "POST":
        i = request.headers.get("X-Ventana", "0")[:40]
        with turno:
            mia = sesiones.pop(i, None)
            if mia is None:
                mia = {}
                while len(sesiones) >= 4: sesiones.pop(next(iter(sesiones)))
            sesiones[i] = mia      # la mas reciente al final
        g.sesion, g.ventana = sesiones[i], i


@app.get("/")
def inicio(): return send_from_directory(AQUI, "interfaz.html")


@app.get("/detalle")
def detalle(): return send_from_directory(AQUI, "detalle.html")


def leer(f):
    """Archivo -> (RGBA sin fondo, si se quito chroma)."""
    try:
        if f.filename.lower().endswith((".psd", ".psb")): im = PSDImage.open(f.stream).composite(force=False).convert("RGBA")
        else: im = Image.open(f.stream).convert("RGBA")
    except Exception: raise Aviso("No pude abrir esa imagen. Usa PNG, JPG, WEBP o PSD.")
    a = np.array(im); al = a[..., 3]
    if not (al > 40).any(): raise Aviso("La imagen está vacía.")
    if (al > 250).mean() <= .995: return a, False
    q = chroma.quitar(a[..., :3])
    if q is None: raise Aviso("No reconozco un fondo chroma. Pide la imagen sobre un fondo de color liso y parejo, o usa un PNG sin fondo.")
    if not (q[0][..., 3] > 40).any(): raise Aviso("Toda la imagen es del color del fondo.")
    return q[0], True


def mejor_chroma(a):
    """El color de fondo que menos se parece a los del personaje."""
    v = a[a[..., 3] > 200][::97, :3].astype(np.float32); c = chroma._croma(v); peor = []
    for n, h, K in (("verde", "#00FF00", (0, 255, 0)), ("rosa magenta", "#FF00FF", (255, 0, 255)), ("azul", "#0000FF", (0, 0, 255))):
        k = chroma._croma(np.float32([K]))[0]; peor.append(((np.clip((c @ k) / (k @ k) - .12, 0, 1)).mean(), n, h))
    m = min(peor, key=lambda p: round(p[0], 3)); return dict(nombre=m[1], hex=m[2])


@app.post("/abrir")
def abrir():
    f = request.files["archivo"]; a, quitado = leer(f); al = a[..., 3]; tam = (a.shape[1], a.shape[0])
    ys, xs = np.nonzero(al > 8)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    with candado:
        E.clear()
        E.update(nombre=os.path.splitext(os.path.basename(f.filename))[0], tam=tam, x=x0, y=y0, p=Personaje(a[y0:y1, x0:x1].copy()), croma=mejor_chroma(a))
    return presenta("Fondo chroma quitado. " if quitado else "")


def presenta(aviso=""):
    p = E["p"]; v = Image.fromarray(p.rgba); v.thumbnail((2000, 2000))
    return jsonify(imagen=b64(v), w=p.W, h=p.H, nombre=E["nombre"], aviso=aviso, croma=E["croma"])


@app.post("/hoja")
def r_hoja():
    p = E.get("p")
    if p is None: raise Aviso("Primero abre la imagen original.")
    a, _ = leer(request.files["archivo"]); ped = json.loads(request.form.get("pedidas", "[]"))
    with candado:
        ps = hoja.piezas(a, esperadas=len(ped))
        if not ps: raise Aviso("No encontré piezas en esa hoja.")
        if len(ps) > 40: raise Aviso("Salieron %d pedazos sueltos. Pídele a Gemini las piezas completas y separadas." % len(ps))
        res = hoja.Acomodador(p.rgba).todas([q for q in ps]); E.pop("rec", None); ks = hoja.nombrar(ps, res, ped, (p.W, p.H))
        sig = E.get("sig", 0); E["hoja"] = {sig + i: q[0] for i, q in enumerate(ps)}; E["sig"] = sig + len(ps)
    sal = []
    for i, (q, (M, v)) in enumerate(zip(ps, res)):
        m = Image.fromarray(q[0]); m.thumbnail((1200, 1200))
        sal.append(dict(id=sig + i, k=ks[i], img=b64(m), w=q[0].shape[1], h=q[0].shape[0], m=np.float64(M).ravel().tolist(), conf=float(v)))
    return jsonify(piezas=sal)


def receta(piezas):
    """Reconstruccion para las piezas colocadas; se guarda para no repetirla."""
    if not piezas: return None
    if any(int(q["id"]) not in E.get("hoja", {}) for q in piezas): raise Aviso("Vuelve a subir la hoja de piezas.")
    llave = json.dumps(piezas, sort_keys=True)
    if E.get("rec", (None,))[0] != llave:
        E["rec"] = (llave, hoja.Reconstruccion(E["p"], [(int(q["k"]), E["hoja"][int(q["id"])], np.float32(q["m"]).reshape(2, 3)) for q in piezas]))
    return E["rec"][1]


def marco():
    """La imagen original completa, vista desde la esquina del personaje."""
    return -E["x"], -E["y"], E["tam"][0] - E["x"], E["tam"][1] - E["y"]


def ampliacion(rec, orden):
    """Vista previa de lo que la hoja agrega fuera de la imagen original."""
    if getattr(rec, "previa", (None,))[0] == orden: return rec.previa[1]
    m = rec.crecer(marco()); sal = None
    if any(m):
        p = rec.pj; e = min(1., 1800 / max(p.W + m[0] + m[2], p.H + m[1] + m[3])); w, h = round((p.W + m[0] + m[2]) * e), round((p.H + m[1] + m[3]) * e)
        z = cv2.resize(rec.zona(m).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        im, et = Image.new("RGBA", (w, h)), np.zeros((h, w), np.uint8)
        for k in orden:
            if k not in rec.partes: continue
            q = rec.fuente(k, -m[0], -m[1], w, h, e); q[~z] = 0; im.alpha_composite(Image.fromarray(q)); et[q[..., 3] > 128] = k
        sal = (b64(im), et, [-m[0], -m[1], p.W + m[0] + m[2], p.H + m[1] + m[3]])
    rec.previa = (orden, sal); return sal


def caja_nueva(rec, ampliar):
    """Lienzo (x0, y0, x1, y1) que ocupa el dibujo con las piezas enteras de la hoja, visto desde la esquina del personaje."""
    a, b, c, d = marco()
    if not ampliar: return a, b, c, d
    x0, y0, x1, y1 = rec.limites(); g = int(.012 * max(c - a, d - b)) + 4
    return x0 - g if x0 < a else a, y0 - g if y0 < b else b, x1 + g if x1 > c else c, y1 + g if y1 > d else d


def vista_nueva(p, r, rec, orden, ampliar):
    """Vista previa del PSD hecho con las piezas de la hoja."""
    x0, y0, x1, y1 = caja_nueva(rec, ampliar); e = min(1., 1800 / max(x1 - x0, y1 - y0)); w, h = round((x1 - x0) * e), round((y1 - y0) * e)
    im, et, ori = Image.new("RGBA", (w, h)), np.zeros((h, w), np.uint8), None
    for k in orden:
        if k in rec.partes: q = rec.cruda(k, x0, y0, w, h, e)
        elif (r == k).any():      # parte marcada a mano, sin pieza en la hoja: sale de la imagen
            m = cv2.resize(np.uint8(r == k), (p.W, p.H), interpolation=cv2.INTER_NEAREST); q = p.rgba.copy(); q[m == 0] = 0
            q = hoja.poner(q, np.float32([[e, 0, -x0 * e], [0, e, -y0 * e]]), (w, h))
        else: continue
        im.alpha_composite(Image.fromarray(q)); et[q[..., 3] > 128] = k
    return b64(im), et, [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


@app.post("/orden")
def r_orden():
    d = request.get_json()
    with candado: rec = receta(d["piezas"]); return jsonify(orden=rec.orden(d["base"]) if rec else [])


def reparto(trazos, piezas=(), orden=()):
    p = E.get("p")
    if p is None: raise Aviso("Primero abre una imagen.")
    rec = receta(piezas)
    s = rec.semillas([int(k) for k in orden]) if rec else np.zeros((p.h, p.w), np.uint8)
    lejos = np.zeros_like(s)
    for t in trazos:
        q = np.round(np.array(t["p"], float).reshape(-1, 2) * p.e).astype(np.int32)
        g = max(1, round(t["g"] * p.e)); k = int(t["k"])
        if rec:   # un trazo a mano manda sobre lo que dijo la hoja alrededor
            z = np.zeros_like(s); cv2.polylines(z, [q], False, 1, g + 14); s[(z > 0) & (lejos == 0)] = 0
        cv2.polylines(s, [q], False, k, g); cv2.polylines(lejos, [q], False, 1, g)
        if len(q) == 1: cv2.circle(s, tuple(int(v) for v in q[0]), max(1, g // 2), k, -1)
    return p, p.repartir(s), rec


@app.post("/repartir")
def r_repartir():
    d = request.get_json()
    with candado:
        p, r, rec = reparto(d["trazos"], d.get("piezas", ()), d.get("orden", ()))
        orden = [int(k) for k in d["orden"]]; sola = bool(rec and d.get("nuevas"))
        amp = vista_nueva(p, r, rec, orden, d.get("ampliar")) if sola else ampliacion(rec, orden) if rec and d.get("ampliar") else None
    tabla = np.zeros((256, 4), np.uint8)
    for k, c in d["colores"].items(): tabla[int(k)] = [int(c[i:i + 2], 16) for i in (1, 3, 5)] + [255]
    return jsonify(mapa=b64(Image.fromarray(tabla[r])), amp=amp and dict(img=amp[0], mapa=b64(Image.fromarray(tabla[amp[1]])), caja=amp[2], sola=sola))


def armar(d):
    """Capas a tamano completo, de abajo hacia arriba: [(nombre, imagen, x, y)], y el lienzo ya ampliado."""
    nombres = {int(x["k"]): x["nombre"] for x in d["orden"]}
    p, r, rec = reparto(d["trazos"], d.get("piezas", ()), list(nombres))
    if not (r > 0).any(): raise Aviso("Da al menos un trazo en cada parte.")
    if rec and d.get("nuevas"):      # las piezas de la hoja van enteras: no se mezclan con los trazos de la imagen
        x0, y0, x1, y1 = caja_nueva(rec, d.get("ampliar")); tam = (int(x1 - x0), int(y1 - y0)); sal = []; ks = list(nombres)
        a_mano = {k: (im, x, y) for k, im, x, y in p.capas(p.afinar(r), ks, relleno(d))} if any(k not in rec.partes for k in ks) else {}
        for k in ks:
            q = rec.entera(k) if k in rec.partes else a_mano.get(k)
            if q is None: continue
            im, x, y = q[0], int(q[1] - x0), int(q[2] - y0); a, b = max(0, -x), max(0, -y)
            im = im[b:max(b, tam[1] - y), a:max(a, tam[0] - x)]
            q = recorta(im, x + a, y + b) if im.size else None
            if q: sal.append((nombres[k], *q))
        return sal, tam
    mg = rec.crecer(marco()) if rec and d.get("ampliar") else (0, 0, 0, 0)
    W, H = E["tam"]; L, T = max(0, mg[0] - E["x"]), max(0, mg[1] - E["y"])
    tam = (W + L + max(0, E["x"] + p.W + mg[2] - W), H + T + max(0, E["y"] + p.H + mg[3] - H)); sal = []
    for k, im, x, y in p.capas(p.afinar(r), list(nombres), relleno(d), rec, mg):
        q = recorta(im, E["x"] + x + L, E["y"] + y + T)
        if q: sal.append((nombres[k], *q))
    return sal, tam


def relleno(d): return min(.2, max(0, float(d["relleno"]) / 100))


def recorta(im, x, y):
    im = Image.fromarray(im); b = im.getchannel("A").getbbox()
    return (im.crop(b), x + b[0], y + b[1]) if b else None


def libre(nombre):
    """Nombre que todavia no existe en Salida."""
    os.makedirs(SALIDA, exist_ok=True); base = re.sub(r'[<>:"/\\|?*]', "_", nombre); n, i = base, 2
    while any(os.path.exists(os.path.join(SALIDA, n + e)) for e in (".psd", ".psb")): n = "%s %d" % (base, i); i += 1
    return n


def escribir(nombre, tam, nodos, sombra=None, fuerza=.5, plasmar=False, color=None, pintado=False):
    """nodos de abajo hacia arriba: capa = (nombre, imagen, x, y); grupo = (nombre, [nodos]).
    sombra: forma del tamano del lienzo; va como capa negra recortada encima de cada capa del dibujo, o pintada en ella (plasmar).
    color: estado de colores.py; va igual, en Multiplicar, o pintado (pintado)."""
    psd = PSDImage.new("RGBA", tam, color=0); minis, puestas = [], []; cs = sombra is not None and Image.fromarray(sombra).getbbox()
    if cs:
        som = sombra.astype(np.float32) / 255 * fuerza; negra = Image.new("RGBA", (cs[2] - cs[0], cs[3] - cs[1])); negra.putalpha(Image.fromarray(sombra).crop(cs))
    tono, tapadas = {}, []
    if color:
        def hojas(q): return [h for n in q[1] for h in hojas(n)] if len(q) == 2 else [q]
        hs = [h for q in nodos for h in hojas(q)]; de = [i for i, q in enumerate(nodos) for _ in hojas(q)]
        for q, c in zip(hs, colores.por_capa(color, [(np.asarray(q[1])[..., 3], q[2], q[3], True, i) for q, i in zip(hs, de)], [np.asarray(q[1])[..., :3] for q in hs])):
            if isinstance(c, str): tapadas.append(q[0])
            elif c is not None: tono[id(q)] = c
    def pon(q, ruta):
        if len(q) == 2:
            gr = psd.create_group(name=q[0])
            for h in q[1]: gr.extend(pon(h, ruta + [q[0]]))
            return [gr]
        n, im, x, y = q; toca = cs and ((sombra[y:y + im.height, x:x + im.width] > 60) & (np.asarray(im)[..., 3] > 60)).any()
        c = tono.get(id(q)); limpia = im
        if c is not None:
            v = np.array(im); v[..., :3] = colores.aplica(v[..., :3], c, color); im = Image.fromarray(v)
            if pintado: limpia, c = im, None
        if toca and plasmar:
            if c is not None: v = np.array(limpia); v[..., :3] = np.round(v[..., :3] * (1 - som[y:y + im.height, x:x + im.width, None])); limpia = Image.fromarray(v)
            v = np.array(im); v[..., :3] = np.round(v[..., :3] * (1 - som[y:y + im.height, x:x + im.width, None])); im = Image.fromarray(v)
            if c is None: limpia = im
        puestas.append((im, x, y, som if toca and not plasmar else None)); m = im.copy(); m.thumbnail((360, 360))
        minis.append(dict(nombre=n, grupo=" / ".join(ruta), img=b64(m)))
        sal = [psd.create_pixel_layer(limpia, name=n, left=x, top=y)]
        if c is not None: k = psd.create_pixel_layer(Image.fromarray(c).convert("RGBA"), name="Color " + n, left=x, top=y); k.blend_mode = BlendMode.NORMAL if "foto" in color else BlendMode.MULTIPLY; k.clipping = True; sal.append(k)
        if toca and not plasmar:
            c = psd.create_pixel_layer(negra, name="Sombra " + n, left=cs[0], top=cs[1]); c.opacity = round(255 * fuerza); c.clipping = True; sal.append(c)
        return sal
    for q in nodos: pon(q, [])
    n = libre(nombre + " capas"); guardar_psd(psd, puestas, os.path.join(SALIDA, n + ".psd"))
    return dict(archivo=n + ".psd", tam=tam, capas=minis, sombras=sum(q[3] is not None for q in puestas), colores=0 if pintado else len(tono), tapadas=tapadas)


@app.post("/guardar")
def r_guardar():
    with candado:
        capas, tam = armar(request.get_json()); r = escribir(E["nombre"], tam, capas)
        return jsonify(**r, crecio=tuple(tam) != tuple(E["tam"]))


@app.post("/carpeta")
def carpeta():
    from java import jclass
    jclass("app.separador.psd.MainActivity").abrirDescargas(); return jsonify(ok=1)


# ---- recortes detallados: parten de las piezas grandes ya armadas
aparte, serie = {}, [0]
detalles = LocalProxy(lambda: aparte.setdefault(g.ventana if g.ventana in ("sombras", "color") else "detalle", {}))      # cada ventana con lo suyo


@app.post("/ventana")
def ventana_detalle():
    d = request.get_json()
    if d.get("orden"):
        with candado: capas, tam = armar(d); cargar(E["nombre"], tam, capas)
    mostrar("http://%s/detalle" % request.host, "Separador PSD - Recortes detallados"); return jsonify(ok=1)


def cargar(nombre, tam, capas, sombra=None, color=None):
    if detalles.get("nombre") == nombre and tuple(detalles["tam"]) == tuple(tam):      # mismo personaje: se conserva
        if sombra is None: sombra = detalles.get("sombra")
        if color is None: color = detalles.get("color")
    serie[0] += 1; detalles.clear(); detalles.update(sombra=sombra, color=color, v=serie[0], nombre=nombre, tam=tam, capas=capas, pj={})


@app.post("/detalle/abrir")
def r_abrir_detalle():
    """Sigue con un PSD que ya esta separado en partes grandes."""
    f = request.files["archivo"]
    try: p = PSDImage.open(f.stream)
    except Exception: raise Aviso("Aquí se abre un PSD que ya tenga las partes separadas en capas.")
    capas, negras, som, tintes, W, H = [], [], sombras.viejas(p), colores.viejos(p), *p.size; pinta = np.full((H, W, 3), 255, np.uint8) if tintes else None; hay = np.zeros((H, W), np.uint8)
    if tintes: tintes += [l for l in p.descendants() if l.clipping and l.kind == "pixel" and l.blend_mode.name == "MULTIPLY" and not any(l is v for v in tintes)]      # los grises que acompanan al color
    ult = np.zeros((H, W), np.uint8)
    def ve(g):
        nonlocal ult
        for l in g:
            if not l.visible: continue
            if l.is_group(): ve(l); continue
            im = l.topil()
            if im is None: continue
            t = Image.new("RGBA", (W, H)); t.paste(im.convert("RGBA"), (l.left, l.top)); q = recorta(np.array(t), 0, 0)
            if any(l is v for v in som): negras.append(np.asarray(t)[..., 3]); continue      # sombra general, no una pieza del dibujo
            if any(l is v for v in tintes):      # color puesto encima de la pieza anterior
                b = np.asarray(t); m = (b[..., 3:] / np.float32(255)) * (ult[..., None] / np.float32(255)); pinta[:] = np.round(pinta * (1 - m + m * (b[..., :3] / np.float32(255)))); hay[m[..., 0] > .5] = 255; continue
            if not l.clipping:
                ult = np.asarray(t)[..., 3]
                if tintes: pinta[ult > 128] = 255
            if q: capas.append((l.name.strip(), *q))
    ve(p)
    if not capas: raise Aviso("Ese PSD no tiene capas con dibujo.")
    if len(capas) > 60: raise Aviso("Ese PSD ya tiene %d capas. Abre uno con las partes grandes." % len(capas))
    with candado: cargar(os.path.splitext(os.path.basename(f.filename))[0].removesuffix(" capas"), (W, H), capas, np.max(negras, 0) if negras else None, colores.de_pintura(pinta, hay) if tintes else None)
    return jsonify(ok=1)


@app.post("/detalle/piezas")
def r_piezas():
    if (request.get_json() or {}).get("v") == detalles.get("v", 0): return jsonify(igual=1)
    with candado:
        sal = []
        for i, (n, im, x, y) in enumerate(detalles["capas"]):
            m = im.copy(); m.thumbnail((1600, 1600)); sal.append(dict(nombre=n, fondo=i in detalles.get("fondos", ()), x=x, y=y, w=im.width, h=im.height, img=b64(m)))
        return jsonify(v=detalles["v"], nombre=detalles["nombre"], tam=detalles["tam"], piezas=sal, sombra=detalles["sombra"] is not None, fuerza=detalles.get("fuerza"), color=paleta(detalles.get("color")), cual=paleta((detalles.get("color") or {}).get("cual")), aviso=detalles.get("aviso"))


def paleta(est): return est and {k: "#%02X%02X%02X" % tuple(c) for k, c in est["pal"].items()}


@app.get("/color")
@app.get("/sombras")
def pagina_sola():
    with open(os.path.join(AQUI, "detalle.html"), encoding="utf8") as f: return f.read().replace("<title>Separador PSD - Recortes detallados</title>", "<title>Separador PSD - %s</title>" % ("Color" if request.path == "/color" else "Sombras"), 1)


@app.post("/color/abrir")
@app.post("/sombras/abrir")
def r_abrir_sola():
    """Un PSD cualquiera, solo para ponerle sombra o color."""
    tinta = g.ventana == "color"
    f = request.files["archivo"]; datos = f.stream.read()
    try: p = PSDImage.open(io.BytesIO(datos))
    except Exception: raise Aviso("No pude abrir ese archivo. Aquí va un PSD con capas.")
    if p.color_mode.name not in ("RGB", "GRAYSCALE") or p.depth not in (8, 16): raise Aviso("Ese PSD no está en RGB de 8 o 16 bits. Conviértelo a RGB y vuelve a abrirlo.")
    if tinta and p.color_mode.name != "RGB": raise Aviso("Ese PSD está en escala de grises y ahí no cabe el color. Conviértelo a RGB y vuelve a abrirlo.")
    ns = sombras.nodos(p)
    if len(ns) > 200: raise Aviso("Ese PSD tiene %d capas sueltas. Agrúpalas y vuelve a abrirlo." % len(ns))
    W, H = p.size; negras = sombras.viejas(p); fuera = negras + (colores.viejos(p) + colores.iguales(p) if tinta else []); som, fuerza = None, None
    if negras:
        som = np.zeros((H, W), np.uint8); fuerza = round(negras[0].opacity / 2.55)
        for l in negras:
            t = Image.new("L", (W, H)); t.paste(l.topil().convert("RGBA").getchannel("A"), (l.left, l.top)); som = np.maximum(som, np.asarray(t))
    capas, sitio, fondos, conc = [], [], [], []
    for i, pila in enumerate(ns):
        l = pila[0]
        if not l.visible: continue
        q = recorta(sombras.aplanar(pila, (W, H), fuera), 0, 0)
        if not q: continue
        capas.append((l.name.strip() or "Capa %d" % (i + 1), *q)); sitio.append(i); lleno = (np.asarray(q[0])[..., 3] > 200).sum() / (W * H)
        if lleno > .92 or lleno > .6 and re.match(r"(fondo|fundo|background|bg)\b", l.name.strip(), re.I): fondos.append(len(capas) - 1)
        elif tinta:
            v = np.asarray(q[0])[::4, ::4]; v = v[v[..., 3] > 200][:, :3].astype(int)
            if len(v) and (v.max(1) - v.min(1) > 40).mean() > .3: conc.append(len(capas) - 1)      # ya viene pintada: multiplicarle otro color la ensucia
    if not capas: raise Aviso("Ese PSD no tiene capas visibles con dibujo.")
    fondos += conc; aviso = "Este PSD ya tenía color encima. Al guardar se cambia por el nuevo en las capas marcadas." if len(fuera) > len(negras) else "Dejé sin marcar las capas que ya vienen pintadas." if conc and len(fondos) < len(capas) else None
    with candado: cargar(os.path.splitext(os.path.basename(f.filename))[0], (W, H), capas, som); detalles.update(datos=datos, sitio=sitio, fondos=fondos if len(fondos) < len(capas) else [], fuerza=fuerza, aviso=aviso, ext=".psb" if p._record.header.version == 2 else ".psd")
    return jsonify(ok=1)


@app.post("/sombras/guardar")
def r_guardar_sombras():
    d = request.get_json(); vigente(d); o = d["sombra"]; W, H = detalles["tam"]; no = set(d.get("quitar", ()))
    with candado:
        m = sombra(o); fuerza = min(1, max(.05, float(o.get("fuerza", 50)) / 100)); pintada = o.get("modo") == "pintada"
        if m is None or not m.any(): raise Aviso("Primero sube la sombra o dibújala.")
        if len(no) == len(detalles["capas"]): raise Aviso("Marca al menos una capa para ponerle sombra.")
        psd, n, faltan = sombras.poner(detalles["datos"], m, fuerza, {detalles["sitio"][i] for i in no}, pintada)
        if not n: raise Aviso("La sombra no toca ninguna de las capas marcadas.")
        # vista previa del archivo, con la sombra ya puesta
        v = np.zeros((H, W, 4), np.float32); som = m[..., None] / np.float32(255) * fuerza
        for i, (_, im, x, y) in enumerate(detalles["capas"]):
            z = np.s_[y:y + im.height, x:x + im.width]; q = np.asarray(im, np.float32) / 255; a = q[..., 3:]; c = q[..., :3] * (1 if i in no else 1 - som[z]); v[z] = np.dstack([c * a + v[z][..., :3] * (1 - a), a + v[z][..., 3:] * (1 - a)])
        a = v[..., 3:]; c = v[..., :3] + 1 - a; ve = Image.fromarray(np.round(np.dstack([np.divide(v[..., :3], np.maximum(a, 1e-6)), a]) * 255).clip(0, 255).astype(np.uint8)); ve.thumbnail((1400, 1400))
        def previa(): psd._record.image_data.set_data(numpy_io.encode_image_data(psd, c if psd.color_mode.name == "RGB" else c.mean(-1, keepdims=True), a), psd._record.header)
        previa(); psd._update_preview = lambda *a, **k: None; n_ = libre(detalles["nombre"] + (" con sombra pintada" if pintada else " con sombra")) + detalles["ext"]; psd.save(os.path.join(SALIDA, n_))
        return jsonify(archivo=n_, tam=detalles["tam"], sombras=n, faltan=faltan, capas=[dict(nombre="Así queda", grupo="", img=b64(ve))])


@app.post("/color/guardar")
def r_guardar_color():
    d = request.get_json(); vigente(d); o = d["color"]; W, H = detalles["tam"]; no = set(d.get("quitar", ()))
    with candado:
        est = color(o); pintado = o.get("modo") == "pintada"
        if est is None: raise Aviso("Primero sube el dibujo coloreado o pinta algo a mano.")
        no |= est.get("sin", set())
        if len(no) == len(detalles["capas"]): raise Aviso("Marca al menos una capa para ponerle color.")
        psd, n, faltan, tapadas = colores.poner(detalles["datos"], est, {detalles["sitio"][i] for i in no}, pintado)
        if not n: raise Aviso("El color no toca ninguna de las capas marcadas.")
        if "foto" in est:      # lo que se ve es la imagen de Gemini, sin tener que armar otra vez lo tapado
            cs = []
            for i, (_, im, x, y) in enumerate(detalles["capas"]): cs.append(None if i in no else est["foto"][y:y + im.height, x:x + im.width])
        else: cs = colores.por_capa(est, [(np.asarray(im)[..., 3], x, y, i not in no) for i, (_, im, x, y) in enumerate(detalles["capas"])])
        v = Image.new("RGBA", (W, H)); som = detalles.get("sombra")
        for (_, im, x, y), c in zip(detalles["capas"], cs):
            if isinstance(c, np.ndarray): q = np.array(im); q[..., :3] = colores.aplica(q[..., :3], c, est); im = Image.fromarray(q)
            v.alpha_composite(im, (x, y))
        q = np.asarray(v, np.float32) / 255; a = q[..., 3:]; c = q[..., :3] * (1 if som is None else 1 - som[..., None] / np.float32(255) * detalles["fuerza"] / 100)
        def previa(): psd._record.image_data.set_data(numpy_io.encode_image_data(psd, c * a + 1 - a, a), psd._record.header)
        previa(); psd._update_preview = lambda *a, **k: None; n_ = libre(detalles["nombre"] + (" con color pintado" if pintado else " con color")) + detalles["ext"]; psd.save(os.path.join(SALIDA, n_)); ve = Image.fromarray(np.round(np.dstack([c, a]) * 255).astype(np.uint8)); ve.thumbnail((1400, 1400))
        return jsonify(archivo=n_, tam=detalles["tam"], sombras=n, faltan=faltan, tapadas=tapadas, capas=[dict(nombre="Así queda", grupo="", img=b64(ve))])


def vigente(d):
    if d["v"] != detalles.get("v"): raise Aviso("Las piezas cambiaron. Vuelve a entrar a esta ventana para cargarlas.")


def pieza(d, i):
    vigente(d)
    if i not in detalles["pj"]: detalles["pj"][i] = Personaje(np.array(detalles["capas"][i][1]))
    return detalles["pj"][i]


@app.post("/detalle/imagen")
def r_imagen():
    """La pieza en grande, para poder acercarse y cortar con precision."""
    d = request.get_json()
    vigente(d)
    with candado: m = detalles["capas"][d["i"]][1].copy(); m.thumbnail((4096, 4096)); return jsonify(img=b64(m))


@app.post("/detalle/cortar")
def r_cortar():
    d = request.get_json()
    with candado:
        p = pieza(d, d["i"]); ms = p.cortar(d["trazos"], 1, d.get("ojos", ())); h, w = p.H, p.W; f = min(1, 2600 / max(h, w)); tam = (max(1, round(w * f)), max(1, round(h * f)))
        v = np.zeros((tam[1], tam[0], 4), np.float32); orden = [int(k) for k in d.get("orden", ())] or list(ms)
        for k in sorted((k for k in orden if k in ms), key=lambda k: k == d.get("activa")):      # la parte elegida se ve completa, encima de las demas
            m = cv2.resize(ms[k], tam, interpolation=cv2.INTER_AREA)[..., None] / np.float32(255); c = d["colores"][str(k)]; v = v * (1 - m) + m * np.float32([int(c[i:i + 2], 16) for i in (1, 3, 5)] + [255])
    a = v[..., 3:] / 255; v[..., :3] /= np.maximum(a, 1e-3); return jsonify(mapa=b64(Image.fromarray(np.clip(v, 0, 255).round().astype(np.uint8))))


# ---- sombras: una forma para todo el personaje, que al guardar se recorta sobre cada capa

def armado(quitar=()):
    """El personaje completo con las capas de la ventana de recortes."""
    im = Image.new("RGBA", tuple(detalles["tam"]))
    for i, (_, c, x, y) in enumerate(detalles["capas"]):
        if i not in quitar: im.alpha_composite(c, (x, y))
    return im


@app.post("/detalle/sombra/pedir")
def r_pedir_sombra():
    """Imagen para mandarle a Gemini y el color con que tiene que pintar."""
    d = request.get_json(); vigente(d)
    with candado:
        im = armado(d.get("quitar", ())); n, h = sombras.color(np.asarray(im)); b = Image.new("RGBA", im.size, "white"); b.alpha_composite(im); b.thumbnail((3000, 3000))
        return jsonify(img=b64(b.convert("RGB")), color=dict(nombre=n, hex=h))


@app.post("/detalle/sombra/subir")
def r_subir_sombra():
    d = json.loads(request.form["datos"]); vigente(d)
    try: rgb = np.array(Image.open(request.files["archivo"].stream).convert("RGB"))
    except Exception: raise Aviso("No pude abrir esa imagen. Usa la que te dio Gemini, en PNG, JPG o WEBP.")
    with candado:
        im = np.asarray(armado(d.get("quitar", ()))); h = sombras.color(im)[1]
        m = sombras.leer(rgb, im, tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)))
        if m is None: raise Aviso("Esa imagen no coincide con tu personaje. Súbela tal como la dio Gemini, con el dibujo completo.")
        if not ((m > 128) & (im[..., 3] > 60)).any(): raise Aviso("No encontré sombras pintadas de %s en esa imagen. Pídesela otra vez a Gemini con el prompt." % sombras.color(im)[0])
        detalles["sombra"] = m
    return jsonify(ok=1)


def sombra(d):
    """La forma final: la de Gemini, si hay, con lo que se agrego o quito a mano (k 2 = sombra, k 1 = luz). O None."""
    W, H = detalles["tam"]; m = detalles.get("sombra") if d.get("hoja") else None
    if m is None and not d.get("trazos"): return None
    m = np.zeros((H, W), np.uint8) if m is None else m.copy()
    for t in d.get("trazos", ()):
        c = trazado(t, W, H)
        if c is None: continue
        v, x, y = c; z = np.s_[y:y + v.shape[0], x:x + v.shape[1]]; m[z] = np.round(m[z] * (1 - v) + (255 * v if int(t["k"]) == 2 else 0))
    return m


@app.post("/detalle/sombra/ver")
def r_ver_sombra():
    d = request.get_json(); vigente(d)
    with candado: m = sombra(d); al = np.asarray(armado(d.get("quitar", ())))[..., 3]
    if m is None: return jsonify(mapa=None)
    im = Image.fromarray(np.dstack([np.zeros((*m.shape, 3), np.uint8), (m.astype(np.uint16) * al // 255).astype(np.uint8)])); im.thumbnail((2600, 2600)); return jsonify(mapa=b64(im))


# ---- color: igual que la sombra, pero cada capa lleva el suyo

@app.post("/detalle/color/pedir")
def r_pedir_color():
    d = request.get_json(); vigente(d)
    with candado: im = armado(d.get("quitar", ())); b = Image.new("RGBA", im.size, "white"); b.alpha_composite(im); b.thumbnail((3000, 3000)); return jsonify(img=b64(b.convert("RGB")))


@app.post("/detalle/color/subir")
def r_subir_color():
    d = json.loads(request.form["datos"]); vigente(d)
    try: rgb = np.array(Image.open(request.files["archivo"].stream).convert("RGB"))
    except Exception: raise Aviso("No pude abrir esa imagen. Usa la que te dio Gemini, en PNG, JPG o WEBP.")
    with candado:
        est = colores.leer(rgb, np.asarray(armado(d.get("quitar", ()))))
        if est is None: raise Aviso("Esa imagen no coincide con tu personaje. Súbela tal como la dio Gemini, con el dibujo completo.")
        if all(max(c) - min(c) < 14 for c in est["pal"].values()): raise Aviso("Esa imagen no tiene color. ¿Subiste la que coloreó Gemini?")
        est["cual"] and est["cual"].update(sin=set(d.get("quitar", ()))); detalles["color"] = est      # sin: capas que Gemini no vio, se quedan como estan
    return jsonify(color=paleta(est), cual=paleta(est.get("cual")))


def color(d):
    """Los colores finales: los de Gemini, si hay, con lo cambiado o pintado a mano. O None."""
    est = detalles.get("color") if d.get("hoja") else None
    if est is None:
        if not d.get("trazos"): return None
        est = colores.vacio(detalles["tam"])
    elif d.get("uso") == "cual" and est.get("cual"): est = est["cual"]      # la imagen de Gemini tal cual
    return colores.corregir(est, {int(k): tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for k, c in d.get("pal", {}).items()}, d.get("trazos", ()))


@app.post("/detalle/color/ver")
def r_ver_color():
    d = request.get_json(); vigente(d); W, H = detalles["tam"]
    with candado: est = color(d); al = armado(set(d.get("quitar", ())) | (est or {}).get("sin", set())).getchannel("A")
    if est is None: return jsonify(mapa=None)
    if "foto" in est: im = Image.fromarray(np.dstack([est["foto"], np.asarray(al)])); im.thumbnail((2400, 2400)); return jsonify(mapa=b64(im), normal=True)
    f = min(1, 1400 / max(W, H)); t = (round(W * f), round(H * f)); im = Image.fromarray(colores.pintar(est["lab"], est["pal"], est["e"] / f, (0, 0, *t))); im.putalpha(al.resize(t)); return jsonify(mapa=b64(im))


PELO, CARA, ATRAS = re.compile(r"cabello|pelo|mech[oó]n|flequillo", re.I), re.compile(r"cabeza|cara|rostro", re.I), re.compile(r"atr[aá]s|detr[aá]s", re.I)


def subgrupos(capas):
    """[(subgrupo, capa)] -> nodos; las seguidas del mismo subgrupo van juntas."""
    sal = []
    for g_, c in capas:
        if g_ and sal and len(sal[-1]) == 2 and sal[-1][0] == g_: sal[-1][1].append(c)
        else: sal.append((g_, [c]) if g_ else c)
    return sal


@app.post("/detalle/guardar")
def r_guardar_detalle():
    d = request.get_json(); pieza(d, 0); R = []      # [nombre, [(subgrupo, capa)]] por pieza, de abajo hacia arriba
    with candado:
        for i, q in enumerate(d["piezas"]):
            n, im, x, y = detalles["capas"][i]
            if q.get("no"): continue
            if not q["trazos"]: R.append([n, [("", (n, im, x, y))]]); continue
            p = pieza(d, i); parte = {int(c["k"]): c for c in q["partes"]}; ojos = q.get("ojos", ()); sal = []
            ks = list(parte); ms = p.cortar(q["trazos"], 1, ojos, ks); mano = {int(t["k"]) for t in q["trazos"]}; N = relleno(d) * max(p.H, p.W)
            llenar = {1: [k for o in ojos for k in o] + [k for k, c in parte.items() if c.get("tinta") or c.get("junto")], **{o[2]: [o[1]] for o in ojos if o[2] not in mano}}
            # solo se inventa relleno donde nadie marco el limite: en lo que sobra y en las partes hechas con un trazo de ayuda
            alcances = {int(t["k"]): N for t in q["trazos"] if not t.get("lazo") and not t.get("limpio") and not t.get("quita")}
            if 1 not in mano: alcances[1] = N
            for o in ojos:      # el globo se asoma poco bajo el parpado, para que no salga por arriba al cerrarlo
                if o[1] in ms: alcances[o[1]] = max(2, .1 * len(np.flatnonzero((ms[o[1]] > 127).any(1))))
            for k, a, dx, dy in p.capas_libres(ms, ks, alcances, llenar):
                z = recorta(solo_tinta(a) if parte[k].get("tinta") else a, x + dx, y + dy)
                if z: sal.append((parte[k].get("sub", ""), (parte[k]["nombre"], *z)))
            R.append([n, sal])
        if not R: raise Aviso("No queda ninguna pieza para guardar.")
        # pelo y cabeza van en un solo grupo: mechones de atras, cabeza, mechones de adelante
        nodos, i = [], 0
        while i < len(R):
            j = i
            while j < len(R) and (PELO.search(R[j][0]) or CARA.search(R[j][0])): j += 1
            tramo = R[i:j]; caras = [q for q in tramo if not PELO.search(q[0])]
            if len(tramo) > 1 and len(caras) == 1:
                c = tramo.index(caras[0]); todo = []; atras = [x for q in tramo[c + 1:] for x in q[1] if ATRAS.search(x[1][0])]
                for q in tramo[:c]: todo += q[1]
                todo += atras + caras[0][1]
                for q in tramo[c + 1:]: todo += [x for x in q[1] if not ATRAS.search(x[1][0])]
                nodos.append((caras[0][0], subgrupos(todo))); i = j; continue
            n, capas = R[i]; nodos.append((n, subgrupos(capas)) if len(capas) > 1 else capas[0][1]) if capas else None; i += 1
        return jsonify(escribir(detalles["nombre"] + " detallado", detalles["tam"], nodos, sombra(d.get("sombra") or {}), min(1, max(.05, float((d.get("sombra") or {}).get("fuerza", 50)) / 100)), (d.get("sombra") or {}).get("modo") == "pintada", color(d.get("color") or {}), (d.get("color") or {}).get("modo") == "pintada"))


VERSION = "android"


@app.get("/version")
def version(): return VERSION


@app.post("/apagar")
def apagar(): threading.Timer(.3, os._exit, [0]).start(); return jsonify(ok=1)


visto = [None]


@app.post("/vivo")
def vivo(): visto[0] = 0; return jsonify(ok=1)


def vigila():
    """Se apaga solo unos 3 minutos despues de cerrar la ventana."""
    while True:
        time.sleep(10)
        if visto[0] is not None:
            visto[0] += 1
            if visto[0] > 18: os._exit(0)


def mostrar(url, titulo="Separador PSD"):
    """En Android la segunda ventana es otra vista dentro de la misma app."""
    from java import jclass
    jclass("app.separador.psd.MainActivity").mostrarDetalle()
