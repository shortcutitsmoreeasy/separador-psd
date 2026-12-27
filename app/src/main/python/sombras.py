"""Sombras pintadas por Gemini (o a mano) -> una sola forma negra para recortar sobre cada capa."""
import io
import cv2, numpy as np
from PIL import Image
from scipy import ndimage as ndi
import chroma
from hoja import amoldar, deformar

COLORES = (("rosa magenta", (255, 0, 255)), ("azul", (0, 0, 255)), ("verde", (0, 255, 0)))


def color(rgba):
    """Color para pintar la sombra: el que menos se parece a los del personaje. (nombre, hex)"""
    c = chroma._croma(rgba[rgba[..., 3] > 200][::97, :3].astype(np.float32)); peor = []
    for n, K in COLORES:
        k = chroma._croma(np.float32([K]))[0]; peor.append((round(float(np.clip((c @ k) / (k @ k) - .12, 0, 1).mean()), 3), n, "#%02X%02X%02X" % K))
    return min(peor, key=lambda p: p[0])[1:]


def _calzar(base, hoja, otra=None):
    """Matriz que lleva la imagen de Gemini al lienzo. otra: (base, hoja) preparadas de otra forma, por si asi se reconocen mejor."""
    res = [_calza(*p) for p in ((base, hoja), otra) if p is not None]; return max(res, key=lambda q: q[1])[0]


def _calza(base, hoja):
    L = 1100; H, W = base.shape; h, w = hoja.shape; a, b = min(1., L / max(H, W)), min(1., L / max(h, w))
    A, B = cv2.resize(hoja, None, fx=b, fy=b, interpolation=cv2.INTER_AREA), cv2.resize(base, None, fx=a, fy=a, interpolation=cv2.INTER_AREA)
    s = cv2.SIFT_create(6000, contrastThreshold=.02); k1, d1 = s.detectAndCompute(A, None); k2, d2 = s.detectAndCompute(B, None)
    if d1 is None or d2 is None or min(len(k1), len(k2)) < 8: return None, 0
    par = [m for m, n in (q for q in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(q) == 2) if m.distance < .8 * n.distance]
    if len(par) < 8: return None, 0
    p, q = np.float32([k1[m.queryIdx].pt for m in par]) / b, np.float32([k2[m.trainIdx].pt for m in par]) / a
    cv2.setRNGSeed(3); M, ok = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=max(H, W) * .008, maxIters=8000, confidence=.999)
    if M is None or ok.sum() < 12: return None, 0
    e = np.linalg.svd(M[:, :2])[1]; r = max(H, W) / max(h, w)
    M = M if .4 * r < e[1] and e[0] < 2.5 * r and e[0] / e[1] < 1.25 else None; return M, ok.sum() if M is not None else 0


def leer(rgb, dibujo, K):
    """rgb: imagen que devolvio Gemini, con la sombra pintada de color K. dibujo: el personaje completo (RGBA).
    Devuelve la sombra (0..255) del tamano del lienzo, o None si no se reconoce el dibujo."""
    H, W = dibujo.shape[:2]; al = dibujo[..., 3]; c = rgb.astype(np.float32)
    a = al[..., None].astype(np.float32) / 255; plano = np.uint8(dibujo[..., :3] * a + 255 * (1 - a)); base = plano.max(-1)
    M = _calzar(base, rgb.max(-1))      # con el canal mas claro la pintura desaparece y quedan las lineas
    if M is None: return None
    # cuanto hay de pintura en cada punto, sin contar la tinta
    v = c.max(-1); k = chroma._croma(np.float32([K]))[0]; cc = chroma._croma(c) * (255 / np.maximum(v, 1))[..., None]
    t = (cc @ k) / (k @ k); otro = np.abs(cc[..., 0] * k[1] - cc[..., 1] * k[0]) / (k @ k); t = np.clip(t - .7 * otro, 0, 1)
    claro = v > 75; fuerte = t[claro & (t > .15)]
    if len(fuerte) < .002 * t.size: return np.zeros((H, W), np.uint8)
    corte = np.clip(.5 * np.percentile(fuerte, 60), .16, .5)
    # al tamano de trabajo y ajuste fino por si Gemini corrio un poco las lineas
    e = min(1., 1600 / max(H, W)); w, h = round(W * e), round(H * e); N = np.float32(M) * e; s = np.hypot(N[0, 0], N[1, 0])
    capa = lambda q: cv2.warpAffine(cv2.GaussianBlur(q, (0, 0), .45 / s) if s < .6 else q, N, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lin = np.repeat(capa(rgb.max(-1))[..., None], 3, 2); chico = np.repeat(cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA)[..., None], 3, 2)
    dentro = cv2.resize(al, (w, h), interpolation=cv2.INTER_AREA) > 40; m = capa(np.float32(claro))
    q = np.dstack([capa(np.float32(claro & (t > corte))) * 255, m * 255, lin[..., 0], np.full((h, w), 255)]).astype(np.uint8)
    f = amoldar(np.dstack([lin, np.full((h, w), 255, np.uint8)]), chico, dentro); q = deformar(q, f)
    peso = q[..., 1].astype(np.float32) / 255; pinta = q[..., 0].astype(np.float32) / 255
    # debajo de la tinta no se ve la pintura: se completa con lo de alrededor
    g = max(1.2, max(h, w) / 900); den = cv2.GaussianBlur(peso, (0, 0), g); p = cv2.GaussianBlur(pinta, (0, 0), g) / np.maximum(den, 1e-3)
    sabe = (den > .25) & dentro
    if not sabe.any(): return np.zeros((H, W), np.uint8)
    _, (iy, ix) = ndi.distance_transform_edt(~sabe, return_indices=True); si = p[iy, ix] > .5
    for v_ in (True, False):      # motas y agujeritos
        n, lb, st, _ = cv2.connectedComponentsWithStats((si == v_).astype(np.uint8), connectivity=4); chica = np.zeros(n, bool); chica[1:] = st[1:, 4] < .00012 * h * w; si = np.where(chica[lb], ~v_, si)
    # contorno liso y a tamano completo
    x = cv2.GaussianBlur(si.astype(np.float32), (0, 0), max(1.5, max(h, w) / 650)); x = cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)
    gy = 1 / (np.sqrt(2 * np.pi) * max(1.5, max(h, w) / 650) / e)      # pendiente del borde: se deja de un pixel
    return np.uint8(np.clip((x - .5) / gy + .5, 0, 1) * 255)


# ---------- PSD ya hechos: se modifica una copia, sin tocar nada mas de lo que trae

def es_sombra(l):
    """Una capa recortada y toda negra es sombra, no dibujo."""
    if not l.clipping or l.kind != "pixel" or l.blend_mode.name != "NORMAL": return False
    im = l.topil()
    if im is None: return False
    v = np.asarray(im.convert("RGBA")); z = v[..., 3] > 60; return z.any() and v[z][:, :3].max() < 12


def viejas(psd):
    """Las capas de la sombra general que ya traiga el PSD: la misma forma repetida sobre varias capas.
    Las sombras hechas a mano, distintas en cada capa, no cuentan: son parte del dibujo y se respetan."""
    ls = [l for l in psd.descendants() if es_sombra(l)]
    if not ls or len(ls) == 1 and not ls[0].name.startswith("Sombra "): return []
    a = np.asarray(ls[0].topil().convert("RGBA"))[..., 3]
    return ls if all(l.bbox == ls[0].bbox and np.array_equal(a, np.asarray(l.topil().convert("RGBA"))[..., 3]) for l in ls[1:]) else []


def pilas(capas):
    sal = []
    for l in capas:
        if l.clipping and sal: sal[-1].append(l)
        else: sal.append([l])
    return sal


def nodos(psd):
    """Lo que va en el primer nivel, cada capa junto con las que se recortan en ella; si todo esta dentro de un solo grupo, lo de adentro."""
    g = psd
    while len(g) == 1 and g[0].is_group(): g = g[0]
    return pilas(g)


def _pone(lienzo, l, tam, base=None):
    """Dibuja una capa sobre lienzo (RGBA, float 0..1). Devuelve su transparencia, para las que se recortan en ella."""
    im = l.topil(); W, H = tam
    if im is None: return np.zeros((H, W), np.float32)
    v = np.zeros((H, W, 4), np.uint8); im = im.convert("RGBA"); x, y = l.left, l.top; a, b = max(0, -x), max(0, -y); q = np.asarray(im)[b:H - y, a:W - x]
    if not q.size: return np.zeros((H, W), np.float32)
    v[y + b:y + b + q.shape[0], x + a:x + a + q.shape[1]] = q; al = v[..., 3] / np.float32(255) * (l.opacity / 255)
    k = l.mask if l.has_mask() else None
    if k is not None and not k.disabled:
        m = np.full((H, W), k.background_color / 255, np.float32); t = k.topil()
        if t is not None:
            t = np.asarray(t.convert("L")); a, b = max(0, -k.left), max(0, -k.top); t = t[b:H - k.top, a:W - k.left]
            if t.size: m[k.top + b:k.top + b + t.shape[0], k.left + a:k.left + a + t.shape[1]] = t / np.float32(255)
        al = al * m
    if base is not None: al = al * base
    c, f = v[..., :3] / np.float32(255), lienzo[..., :3]; n = l.blend_mode.name; fa = lienzo[..., 3:]
    if n in ("MULTIPLY", "LINEAR_BURN", "DARKEN"): c = c * (1 - fa) + fa * (c * f if n == "MULTIPLY" else np.minimum(c, f) if n == "DARKEN" else np.clip(c + f - 1, 0, 1))
    elif n in ("SCREEN", "LIGHTEN", "LINEAR_DODGE"): c = c * (1 - fa) + fa * (1 - (1 - c) * (1 - f) if n == "SCREEN" else np.maximum(c, f) if n == "LIGHTEN" else np.clip(c + f, 0, 1))
    a = al[..., None]; t = a + fa * (1 - a); lienzo[..., :3] = (c * a + f * fa * (1 - a)) / np.maximum(t, 1e-6); lienzo[..., 3:] = t
    return al


def aplanar(pila, tam, fuera=()):
    """Un nodo del PSD como se ve, sin las capas de fuera. RGBA uint8 del tamano del lienzo."""
    l = pila[0]
    if len(pila) == 1 and l.kind == "pixel" and l.opacity == 255 and not l.has_mask():      # lo comun: no hay nada que mezclar
        v = Image.new("RGBA", tam); im = l.topil()
        if im is not None: v.paste(im.convert("RGBA"), (l.left, l.top))
        return np.asarray(v)
    v = np.zeros((tam[1], tam[0], 4), np.float32)
    def ve(capas):
        base = None
        for q in capas:
            if not q.clipping: base = None
            if not q.visible:
                if not q.clipping: base = 0
                continue
            if q.is_group(): ve(q); continue
            if q.kind in ("pixel", "smartobject", "type", "shape") and not any(q is f for f in fuera):
                if q.clipping and isinstance(base, int): continue
                a = _pone(v, q, tam, base if q.clipping else None); base = base if q.clipping else a
    ve(pila); return np.round(v * 255).astype(np.uint8)


def poner(datos, sombra, fuerza, quitar=(), plasmar=False):
    """Agrega la sombra a cada capa visible del PSD: como capa recortada, o pintada en sus pixeles. (psd, cuantas, cuantas no se pudieron pintar)"""
    from psd_tools import PSDImage
    psd = PSDImage.open(io.BytesIO(datos)); W, H = psd.size; cs = Image.fromarray(sombra).getbbox(); negra = Image.new("RGBA", (cs[2] - cs[0], cs[3] - cs[1])); negra.putalpha(Image.fromarray(sombra).crop(cs))
    ver = psd._record.header.version; hechas = [0, 0]; som = sombra.astype(np.float32) / 255 * fuerza
    def toca(l):
        x0, y0, x1, y1 = max(0, l.left), max(0, l.top), min(W, l.right), min(H, l.bottom); return x1 > x0 and y1 > y0 and (sombra[y0:y1, x0:x1] > 60).any()
    def pinta(l):
        w, h = l.width, l.height; f = np.ones((h, w), np.float32); x, y = l.left, l.top; a, b = max(0, -x), max(0, -y); q = som[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]; f[b:b + q.shape[0], a:a + q.shape[1]] -= q
        for info, ch in zip(l._record.channel_info, l._channels):
            if int(info.id) not in ((0, 1, 2) if psd.color_mode.name == "RGB" else (0,)): continue
            t = ">u2" if psd.depth == 16 else np.uint8; v = np.frombuffer(ch.get_data(w, h, psd.depth, ver), t).reshape(h, w)
            ch.set_data(np.round(v * f).astype(t).tobytes(), w, h, psd.depth, ver); info.length = len(ch.data) + 2
    def ve(g, ps):
        for p in ps:
            l = p[0]
            if not l.visible: continue
            if l.is_group(): ve(l, pilas(l)); continue
            if l.kind not in ("pixel", "smartobject", "type", "shape") or l.clipping or l.blend_mode.name != "NORMAL" or not toca(l): continue      # las que multiplican ya se oscurecen con lo de abajo
            hechas[0] += 1
            if plasmar and all(q.kind == "pixel" for q in p):
                for q in p: q.blend_mode.name == "NORMAL" and pinta(q)
                continue
            hechas[1] += plasmar
            c = psd.create_pixel_layer(negra, name="Sombra " + l.name.strip(), left=cs[0], top=cs[1]); c.opacity = round(255 * fuerza); c.clipping = True
            psd.remove(c); g.insert(list(g).index(p[-1]) + 1, c)
    ns = nodos(psd); padre = ns[0][0].parent; antes = viejas(psd); van = []
    for l in antes: l.parent.remove(l)      # la sombra anterior se cambia por la nueva
    for i, p in enumerate(ns):
        p = [l for l in p if not any(l is v for v in antes)]
        if p and i not in quitar: van.append(p)
    ve(padre, van); return psd, hechas[0], hechas[1]
