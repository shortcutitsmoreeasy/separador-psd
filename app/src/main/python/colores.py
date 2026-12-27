"""Dibujo coloreado por Gemini (o a mano) -> colores planos para multiplicar sobre cada capa.
Un estado es dict(lab, sabe, pal, e): lab = numero de color por punto (en chico), sabe = donde se vio de verdad, pal = {numero: (r, g, b)}, e = escala."""
import io
import cv2, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from hoja import amoldar, deformar
from nucleo import trazado
from sombras import _calzar, aplanar, nodos, pilas, viejas

LADO = 1280


def _lab(c): return cv2.cvtColor(np.float32(c).reshape(-1, 1, 3) / 255, cv2.COLOR_RGB2Lab)[:, 0]


def _lineas(v):
    """Solo las lineas, sin importar de que color este pintado: cada punto contra lo mas claro que tiene cerca."""
    r = max(3, round(max(v.shape) / 130)) | 1; f = cv2.GaussianBlur(cv2.dilate(v, np.ones((r, r), np.uint8)), (0, 0), r / 2)
    return np.uint8(np.clip(v / np.maximum(f.astype(np.float32), 24) * 255, 0, 255))


def _picos(c, tope=40, sep=10., minimo=.0004, ya=()):
    """Los colores que mas se repiten, sin juntar los que se distinguen a simple vista. En Lab."""
    ya = [np.float32(p) for p in ya]
    if not len(c): return ya
    k, n = np.unique(np.round(c / 3).astype(np.int32), axis=0, return_counts=True)
    if len(k) > 4000: o = np.argsort(-n)[:4000]; k, n = k[o], n[o]
    x = k.astype(np.float32) * 3; n = n.astype(np.float32); D = np.linalg.norm(x[:, None] - x[None], axis=2); vivo = np.ones(len(x), bool); total = n.sum()
    for p in ya: vivo &= np.linalg.norm(x - p, axis=1) > sep
    while len(ya) < tope and vivo.any():
        q = (D < 5) @ (n * vivo); q[~vivo] = 0; i = int(q.argmax())
        if q[i] < minimo * total: break
        z = (D[i] < 5) & vivo; p = (x[z] * n[z][:, None]).sum(0) / n[z].sum(); ya.append(p); vivo &= (np.linalg.norm(x - p, axis=1) > sep) & (D[i] > 5)
    return ya


def _cerca(c, P):
    """Indice del color mas parecido y que tan lejos queda."""
    i, m = np.zeros(len(c), np.int32), np.full(len(c), 1e9, np.float32)
    for j, p in enumerate(P):
        d = ((c - p) ** 2).sum(1); z = d < m; i[z] = j; m[z] = d[z]
    return i, np.sqrt(m)


def _estado(lab, sabe, P, e):
    """Ordena los colores del mas usado al menos usado y quita motas. lab: indices en P."""
    h, w = lab.shape
    if not sabe.any(): return None
    def llena(l, s):
        if s.all(): return l
        iy, ix = ndi.distance_transform_edt(~s, return_distances=False, return_indices=True); return l[iy, ix]
    lab = llena(lab, sabe); mota = np.zeros((h, w), bool)
    for k in np.unique(lab):
        n, lb, st, _ = cv2.connectedComponentsWithStats((lab == k).astype(np.uint8), connectivity=8); ch = np.zeros(n, bool); ch[1:] = st[1:, 4] < .000012 * h * w; mota |= ch[lb]
    if not mota.all(): lab = llena(lab, ~mota)
    ks, n = np.unique(lab[sabe], return_counts=True); ks = ks[np.argsort(-n)]; sal = np.ones((h, w), np.uint8); pal = {}
    rgb = np.clip(cv2.cvtColor(np.float32(P).reshape(-1, 1, 3), cv2.COLOR_Lab2RGB)[:, 0] * 255, 0, 255).round().astype(int)
    for i, k in enumerate(ks):
        c = rgb[k]; c = np.array([255] * 3) if c.min() > 246 else c; sal[lab == k] = i + 1; pal[i + 1] = tuple(int(v) for v in c)
    return dict(lab=sal, sabe=sabe, pal=pal, e=e)


def _mapa(x, tam, e, dx=0, dy=0, fondo=0):
    """Una capa en grande que empieza en dx, dy, vista en el lienzo chico."""
    return cv2.warpAffine(cv2.GaussianBlur(x, (0, 0), .45 / e) if e < .6 else x, np.float32([[1 / e, 0, .5 / e - .5 - dx], [0, 1 / e, .5 / e - .5 - dy]]), tam, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=fondo)


def _foto(rgb, M, f, dibujo, e):
    """La imagen de Gemini tal cual, calzada sobre el dibujo a tamano completo, con sus colores para poder cambiarlos."""
    H, W = dibujo.shape[:2]; s = np.hypot(M[0][0], M[1][0]); al = dibujo[..., 3]
    g = cv2.warpAffine(cv2.GaussianBlur(rgb, (0, 0), .45 / s) if s < .6 else rgb, np.float32(M), (W, H), flags=cv2.INTER_CUBIC if s > 1 else cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    g = deformar(np.dstack([g, np.full((H, W), 255, np.uint8)]), f, e)
    g = np.where(g[..., 3:] > 250, g[..., :3], 255).astype(np.uint8); w, h = f.shape[1], f.shape[0]
    c = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA); a = cv2.resize(al, (w, h), interpolation=cv2.INTER_AREA)
    # el blanco del papel que se mete en la orilla del personaje no es color suyo
    papel = cv2.copyMakeBorder((c.min(-1) > 236).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1); _, lb = cv2.connectedComponents(papel, connectivity=4); papel = (lb == lb[0, 0])[1:-1, 1:-1]
    r = max(1, round(max(h, w) / 900)); orilla = cv2.distanceTransform(cv2.copyMakeBorder((a > 128).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1] < 5 * r
    papel = cv2.dilate((papel & orilla).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; papel &= orilla
    q = cv2.bilateralFilter(c, 5, 22, 3); borde = (cv2.dilate(q, np.ones((3, 3))) - cv2.erode(q, np.ones((3, 3)))).max(-1) > 34
    y = c.max(-1); fina = cv2.morphologyEx(y, cv2.MORPH_CLOSE, np.ones((6 * r + 1,) * 2, np.uint8)).astype(int) - y > 40
    dentro = a > 128; sabe = dentro & ~papel & ~(cv2.dilate((borde | fina).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if sabe.sum() < 50: return None
    # se compara cada tono una sola vez, no punto por punto
    v = q[sabe] >> 2; u, vu = np.unique(v[:, 0].astype(np.int32) << 12 | v[:, 1].astype(np.int32) << 6 | v[:, 2], return_inverse=True); L = _lab(np.stack([u >> 12, u >> 6 & 63, u & 63], 1) * 4 + 1.5)
    P = _picos(L[vu[::max(1, len(vu) // 400000)]]); lab = np.zeros((h, w), np.int32); lab[sabe] = _cerca(L, P)[0][vu]; est = _estado(lab, sabe, P, e)
    # ahi va el color de al lado con la linea del dibujo original
    z = cv2.warpAffine(papel.astype(np.float32), np.float32([[e, 0, .5 * e - .5], [0, e, .5 * e - .5]]), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP); ys, xs = np.nonzero(z > .02)
    if len(ys):
        t = al[ys, xs].astype(np.float32)[:, None] / 255; p = np.uint8(dibujo[..., :3].max(-1)); v = np.float32([est["pal"].get(k, (255,) * 3) for k in range(max(est["pal"]) + 1)])[est["lab"][np.minimum((ys * e).astype(int), h - 1), np.minimum((xs * e).astype(int), w - 1)]]
        v *= _lineas(np.uint8(p * (al > 0) + 255 * (al == 0)))[ys, xs][:, None] / np.float32(255); m = z[ys, xs][:, None]; g[ys, xs] = np.round(np.minimum(g[ys, xs], g[ys, xs] * (1 - m) + v * m)).clip(0, 255)
    return dict(est, foto=g)


def leer(rgb, dibujo):
    """rgb: el mismo dibujo, coloreado. dibujo: el personaje completo (RGBA). None si no se reconoce."""
    H, W = dibujo.shape[:2]; a = dibujo[..., 3:].astype(np.float32) / 255; plano = np.uint8(dibujo[..., :3] * a + 255 * (1 - a)); base = plano.max(-1)
    M = _calzar(base, rgb.max(-1), (_lineas(base), _lineas(rgb.max(-1))))
    if M is None: return None
    e = min(1., LADO / max(H, W)); w, h = round(W * e), round(H * e); N = np.float32(M) * e; s = np.hypot(N[0, 0], N[1, 0])
    c = cv2.warpAffine(cv2.GaussianBlur(rgb, (0, 0), .45 / s) if s < .6 else rgb, N, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    b = cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA); dentro = cv2.resize(dibujo[..., 3], (w, h), interpolation=cv2.INTER_AREA) > 128
    f = amoldar(np.dstack([np.repeat(_lineas(c.max(-1))[..., None], 3, 2), np.full((h, w), 255, np.uint8)]), np.repeat(_lineas(b)[..., None], 3, 2), dentro)
    c = deformar(np.dstack([c, np.full((h, w), 255, np.uint8)]), f)[..., :3]
    # donde se lee el color: lejos de la tinta y de los bordes entre colores, que en la imagen salen mezclados
    r = max(1, round(max(h, w) / 900)); K = np.ones((2 * r + 1,) * 2, np.uint8); q = cv2.bilateralFilter(c, 5, 22, 3)
    borde = (cv2.dilate(q, np.ones((3, 3))) - cv2.erode(q, np.ones((3, 3)))).max(-1) > 34; tinta = b < 100
    bien = dentro & ~(cv2.dilate((tinta | borde).astype(np.uint8), K) > 0)
    # entre rayas muy juntas no hay donde leer con calma: se toma lo mas claro de cada huequito
    lejos = cv2.distanceTransform((~bien).astype(np.uint8), cv2.DIST_L2, 3) > 5 * r
    raya = dentro & lejos & (b > 170); q = np.where(raya[..., None], cv2.dilate(q, np.ones((3, 3))), q); sabe = bien | raya
    if sabe.sum() < 50: return None
    ys, xs = np.nonzero(sabe); v = q[ys, xs].astype(np.float32); t = b[ys, xs].astype(np.float32) / 255; L = _lab(v); blanco = (t > .92) & bien[ys, xs]
    # en los grises del dibujo el color puede venir ya oscurecido por el gris; se descuenta si asi coincide con un color ya visto
    L2 = _lab(np.clip(v / np.maximum(t, .3)[:, None], 0, 255)); L3 = _lab(np.clip(v / np.maximum(t, .6)[:, None], 0, 255)); paso = max(1, len(L) // 400000)
    P = _picos(L[blanco][::paso]) if blanco.sum() > 400 else _picos(L[::paso])
    d = np.minimum(_cerca(L, P)[1], _cerca(L2, P)[1]); resto = L3[(d > 14) & ~blanco]
    if len(resto) > .0004 * len(L): P = _picos(resto, 48, minimo=max(.02, .0004 * len(L) / len(resto)), ya=P)
    i, d = _cerca(L, P); j, d2 = _cerca(L2, P); lab = np.zeros((h, w), np.int32); lab[ys, xs] = np.where(~blanco & (d2 < d), j, i)
    est = _estado(lab, sabe, P, e)
    if est: est["cual"] = _foto(rgb, M, f, dibujo, e)
    return est


def de_pintura(rgb, alfa):
    """Estado a partir de un color ya puesto a mano (sin tinta)."""
    H, W = alfa.shape; e = min(1., LADO / max(H, W)); w, h = round(W * e), round(H * e); c = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA); s = cv2.resize(alfa, (w, h), interpolation=cv2.INTER_AREA) > 128
    borde = (cv2.dilate(c, np.ones((3, 3))) - cv2.erode(c, np.ones((3, 3)))).max(-1) > 24
    if (s & ~borde).sum() > 50: s &= ~borde
    if not s.any(): return None
    L = _lab(c[s]); P = _picos(L[::max(1, len(L) // 400000)], sep=6.)
    if not P: return None
    lab = np.zeros((h, w), np.int32); lab[s] = _cerca(L, P)[0]; return _estado(lab, s, P, e)


def vacio(tam):
    W, H = tam; e = min(1., LADO / max(H, W)); m = (round(H * e), round(W * e)); return dict(lab=np.ones(m, np.uint8), sabe=np.ones(m, bool), pal={1: (255, 255, 255)}, e=e)


def corregir(est, pal, trazos):
    """Cambia colores de la lista y agrega lo pintado a mano."""
    lab, sabe, e = est["lab"].copy(), est["sabe"].copy(), est["e"]; h, w = lab.shape; p = dict(est["pal"]); p.update(pal)
    for t in trazos:
        if int(t["k"]) not in p: continue
        c = trazado({**t, "p": [(x * e, y * e) for x, y in t["p"]], "g": max(1, t["g"] * e)}, w, h)
        if c is None: continue
        v, x, y = c; z = np.s_[y:y + v.shape[0], x:x + v.shape[1]]; lab[z][v > .5] = int(t["k"]); sabe[z][v > .5] = True
    sal = dict(lab=lab, sabe=sabe, pal=p, e=e)
    if "foto" in est: sal.update(foto=_recolorea(est, lab, p), sin=est.get("sin", set()))
    return sal


def _recolorea(est, lab, pal):
    """La foto con los colores cambiados: cada punto se mueve lo que se movio su color, y las lineas se quedan."""
    g, l0, p0, e = est["foto"], est["lab"], est["pal"], est["e"]; H, W = g.shape[:2]; cambio = [(a, b) for a, b in {(int(u) // 256, int(u) % 256) for u in np.unique(l0.astype(np.int32) * 256 + lab)} if tuple(p0[a]) != tuple(pal[b])]
    if not cambio: return g
    g = g.copy()
    for a, b in cambio:
        m = cv2.dilate(((l0 == a) & (lab == b)).astype(np.uint8), np.ones((3, 3), np.uint8)); x, y, w, h = cv2.boundingRect(m); x0, y0, x1, y1 = max(0, int(x / e) - 4), max(0, int(y / e) - 4), min(W, int((x + w) / e) + 5), min(H, int((y + h) / e) + 5)
        k = cv2.warpAffine(cv2.GaussianBlur(((l0 == a) & (lab == b)).astype(np.float32), (0, 0), .8), np.float32([[e, 0, (x0 + .5) * e - .5], [0, e, (y0 + .5) * e - .5]]), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[..., None]
        z = est["foto"][y0:y1, x0:x1].astype(np.float32); t = np.clip((z.max(-1, keepdims=True) + 8) / (max(p0[a]) + 8), 0, 1); v = g[y0:y1, x0:x1]; v[:] = np.round(v + k * t * (np.float32(pal[b]) - np.float32(p0[a]))).clip(0, 255)
    return g


def _capas_foto(est, capas, dib):
    """La imagen de Gemini repartida entre las capas. Lo que otra tapa se arma con el dibujo de la capa y los colores que se ven en ella,
    buscando cada tono en su igual: lo negro toma el color que Gemini le puso a lo negro, y asi."""
    lab, sabe, pal, e, g = est["lab"], est["sabe"], est["pal"], est["e"], est["foto"]; h, w = lab.shape; Hc, Wc = g.shape[:2]; cubre = np.zeros((Hc, Wc), np.uint8); sal = [None] * len(capas); vistos = {}; r = max(1, round(max(h, w) / 900)); R = max(2, round(max(Hc, Wc) / 900)); falta = []
    def tonos(d, al, x, y):
        v = np.where(al > 0, d.max(-1), 255).astype(np.uint8)
        s = _mapa(v, (w, h), e, x, y, 255); tinta = cv2.morphologyEx((s < 95).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * r + 1,) * 2)) > 0
        return v, np.where(tinta, 0, np.where(s > 190, 2, np.where(s < 95, 3, 1)))      # 0 negro macizo, 1 gris, 2 blanco, 3 linea
    def arma(i, a, fu, l, cl_de=None):
        """Colores en chico para toda la capa a partir de los puntos fu."""
        al, x, y = capas[i][:3]; v, cl = tonos(dib[i], al, x, y); de = cl if cl_de is None else cl_de; q = np.zeros((h, w), np.int32)
        ys, xs = np.nonzero(a); z = np.s_[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5]
        if cl_de is not None: ys, xs = np.nonzero(a | fu); z = np.s_[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5]
        c, d, f, m = cl[z], de[z], fu[z], l[z]; o = np.zeros(c.shape, np.int32)
        claros = f & (d != 0)
        for k in (0, 1, 2, 3):
            b = f & (d == k) if k != 3 else claros
            if k != 3 and b.sum() < 30: b = np.zeros_like(b) if k == 0 else claros
            if not b.any(): continue
            iy, ix = ndi.distance_transform_edt(~b, return_distances=False, return_indices=True); u = c == k; o[u] = m[iy, ix][u]
        ks = [int(k) for k in np.unique(o) if k]
        if len(ks) > 1:      # contornos calmados, sin pasar de un tono a otro
            n = o.copy()
            for u, s in ((c == 0, max(3, np.sqrt(a.sum()) / 30)), (c != 0, max(1.5, np.sqrt(a.sum()) / 90))):
                den = cv2.GaussianBlur(u.astype(np.float32), (0, 0), s) + 1e-4; mejor = np.full(o.shape, -1, np.float32)
                for k in ks:
                    t = cv2.GaussianBlur(((o == k) & u).astype(np.float32), (0, 0), s) / den; b = u & (t > mejor) & (o > 0); mejor[b] = t[b]; n[b] = k
            o = n
        q[z] = o; return v, cl, q
    def rehace(i, v, cl, q, donde=None):
        """El dibujo de la capa con esos colores, a tamano completo (solo la caja donde hace falta)."""
        al, x, y = capas[i][:3]; H, W = al.shape
        if donde is not None:
            c = dib[i][..., :3].copy(); bx, by, bw, bh = cv2.boundingRect(donde.astype(np.uint8))
            if bw: p = np.s_[by:by + bh, bx:bx + bw]; c[p] = _rehace(dib[i][p], x + bx, y + by, _lineas(v)[p], cl, q)
            return c
        return _rehace(dib[i][..., :3], x, y, _lineas(v), cl, q)
    def _rehace(d, x, y, li, cl, q):
        H, W = li.shape; M = np.float32([[e, 0, (x + .5) * e - .5], [0, e, (y + .5) * e - .5]]); hay = q > 0
        if not hay.any(): return d[..., :3].copy()
        iy, ix = ndi.distance_transform_edt(~hay, return_distances=False, return_indices=True); c = pintar(q[iy, ix], pal, e, (x, y, W, H)).astype(np.float32)
        ch = lambda m: cv2.warpAffine(m.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[..., None]
        maciza = ch(cv2.dilate((cl == 0).astype(np.uint8), np.ones((3, 3), np.uint8))); t = li[..., None] / np.float32(255); c *= t * (1 - maciza) + maciza; k = ch((~hay) & (cl == 0)); return np.round(c * (1 - k) + d[..., :3] * k).clip(0, 255).astype(np.uint8)
    for i in range(len(capas) - 1, -1, -1):
        al, x, y, lleva = capas[i][:4]; H, W = al.shape; x0, y0, x1, y1 = max(0, x), max(0, y), min(Wc, x + W), min(Hc, y + H)
        if x1 <= x0 or y1 <= y0 or not al.any(): continue
        z, u = np.s_[y0:y1, x0:x1], np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        if lleva:
            a = _mapa(al, (w, h), e, x, y) > 110; tapa = cv2.resize(cubre, (w, h), interpolation=cv2.INTER_AREA); fu = a & sabe & (cv2.dilate(tapa, np.ones((2 * r + 1,) * 2, np.uint8)) < 20); cu = cubre[z]; ve = (al[u] > 8) & (cu < 235)
            if fu.sum() < 12: fu = a & sabe & (tapa < 128)
            lejos = fu & (cv2.dilate(tapa, np.ones((4 * r + 1,) * 2, np.uint8)) < 20)      # junto a otra capa el color puede ser de ella
            if lejos.sum() > .5 * fu.sum(): fu = lejos
            if ve.sum() < max(12, .01 * (al > 8).sum()): sal[i] = "tapada"; falta.append((i, a)) if a.any() else None
            else:
                todo = al[u].size == al.size and not (cu > 8).any()
                if todo: c = g[z].copy()
                else:
                    v, cl, q = arma(i, a, fu, lab); f = g[z]; cerca = cv2.dilate((cu > 20).astype(np.uint8), np.ones((2 * R + 1,) * 2, np.uint8)) > 0; donde = np.ones((H, W), bool); donde[u] = cerca; c = rehace(i, v, cl, q, donde & (al > 0)); t = c[u].astype(np.int32)
                    # la linea de la capa de arriba no se queda pegada en la de abajo
                    ajena = cerca & (t.max(-1) - f.max(-1).astype(np.int32) > 45); usa = (cu < 235) & ~ajena; c[u][usa] = f[usa]
                sal[i] = c; vistos[i] = (a, fu)
        cubre[z] = np.maximum(cubre[z], al[u])
    # una capa que no se ve nada toma los colores de la parte de su misma pieza que tiene debajo
    for i, a in falta:
        if len(capas[i]) < 5: continue
        j = max((j for j in vistos if len(capas[j]) > 4 and capas[j][4] == capas[i][4]), key=lambda j: (vistos[j][0] & a).sum(), default=None)
        if j is None or not (vistos[j][0] & a).any() or not vistos[j][1].any(): continue
        cj = tonos(dib[j], *capas[j][:3])[1]; sal[i] = rehace(i, *arma(i, a, vistos[j][1], lab, cj))
    return sal


def aplica(rgb, c, est):
    """Los pixeles de una capa con su color: el de Gemini tal cual, o multiplicado."""
    return c if "foto" in est else np.round(rgb * (c / np.float32(255))).astype(np.uint8)


def pintar(lab, pal, e, caja, dx=0, dy=0):
    """Los colores a tamano completo, con el borde entre ellos liso. caja = (x, y, w, h) del lienzo; lab empieza en dx, dy (en chico)."""
    x, y, w, h = caja; sg = max(1.2, LADO * .0008); M = np.float32([[e, 0, (x + .5) * e - .5 - dx], [0, e, (y + .5) * e - .5 - dy]]); ks = [int(k) for k in np.unique(lab)]
    if len(ks) == 1: return np.full((h, w, 3), pal[ks[0]], np.uint8)
    gy = e / (np.sqrt(2 * np.pi) * sg); suma, peso, mejor, cual = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), np.full((h, w), -1, np.float32), np.zeros((h, w, 3), np.uint8)
    for k in ks:
        m = cv2.GaussianBlur((lab == k).astype(np.float32), (0, 0), sg, borderType=cv2.BORDER_REPLICATE); m = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        z = m > mejor; mejor[z] = m[z]; cual[z] = pal[k]; m = np.clip((m - .5) / gy + .5, 0, 1); peso += m; suma += m[..., None] * np.float32(pal[k])
    v = np.round(suma / np.maximum(peso, 1e-3)[..., None]).clip(0, 255).astype(np.uint8); z = peso < .5; v[z] = cual[z]; return v


def _seguir(lab, fu, a, libre, margen, est_lado):
    """Completa el color donde la capa no se ve o es pura tinta, a partir de sus zonas grandes: las manchitas del borde no se estiran."""
    f = np.zeros(lab.shape, np.uint8); ks = [int(k) for k in np.unique(lab[fu])]
    if len(ks) > 1:
        for r in (max(3, round(np.sqrt(fu.sum()) / 22)), 3, 2):
            K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
            for k in ks: f |= cv2.morphologyEx(((lab == k) & fu).astype(np.uint8), cv2.MORPH_OPEN, K, borderValue=0)
            if f.sum() > .3 * fu.sum(): break
    f = f > 0
    if f.sum() < .1 * fu.sum(): f = fu
    iy, ix = ndi.distance_transform_edt(~f, return_distances=False, return_indices=True); q = lab[iy, ix]; ks = np.unique(q)
    if len(ks) > 1:      # contornos calmados en lo inventado
        s = max(2., np.sqrt(a.sum()) / 45); m, z = np.full(q.shape, -1, np.float32), q.copy()
        for k in ks:
            g = cv2.GaussianBlur((q == k).astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REPLICATE); w = g > m; m[w] = g[w]; z[w] = k
        q = z
    cerca = ndi.distance_transform_edt(~fu) < max(8, max(est_lado) / 200)
    # pegadas al borde de la capa quedan manchitas del color de la vecina: esas no cuentan
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); orilla = cv2.distanceTransform(cv2.copyMakeBorder(libre.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1] < margen; ok = np.zeros(fu.shape, bool)
    for k in ks:
        m = ((lab == k) & fu).astype(np.uint8); n, lb = cv2.connectedComponents(m, connectivity=8); t = np.bincount(lb.ravel(), minlength=n); firme = np.bincount(lb[cv2.erode(m, K, borderValue=0) > 0], minlength=n) > 0
        va = firme | (np.bincount(lb[orilla], minlength=n) < .5 * t); va[0] = False; ok |= va[lb]
    if ok.any(): fu = ok
    # pegado a lo visible manda lo visible, para que no se note la union bajo las lineas
    d, (iy, ix) = ndi.distance_transform_edt(~fu, return_indices=True); c = d < max(3, max(lab.shape) / 250); q[c] = lab[iy, ix][c]
    c = libre & ~orilla & cerca; q[c] = lab[c]; return q      # lo que se ve queda igual que en la vista previa


def por_capa(est, capas, dib=None):
    """El color de cada capa, tambien debajo de las que la tapan: ahi sigue el color de lo que si se ve de esa misma capa.
    capas: [(alfa, x, y, lleva)] de abajo hacia arriba, con la pieza de la que salio al final si es un recorte; dib: el dibujo de cada una. Da RGB del tamano de cada una, None si no lleva, o "tapada"."""
    if "foto" in est: return _capas_foto(est, capas, dib)
    lab, sabe, e = est["lab"], est["sabe"], est["e"]; h, w = lab.shape; cubre = np.zeros((h, w), np.uint8); sal = [None] * len(capas); zonas = [None] * len(capas); puesto = {}; r = max(2, round(max(h, w) / 500)); K = np.ones((2 * r + 1,) * 2, np.uint8)
    for i in range(len(capas) - 1, -1, -1):
        al, x, y, lleva = capas[i][:4]; H, W = al.shape
        a = cv2.warpAffine(cv2.GaussianBlur(al, (0, 0), .45 / e) if e < .6 else al, np.float32([[1 / e, 0, .5 / e - .5 - x], [0, 1 / e, .5 / e - .5 - y]]), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 110
        if lleva and a.any():
            libre = a & (cubre == 0); vis = a & (cv2.dilate(cubre, K) == 0); fu = vis & sabe
            if fu.sum() < 12: fu = libre & sabe
            if fu.sum() >= 4:
                ys, xs = np.nonzero(a); y0, y1, x0, x1 = max(0, ys.min() - 4), ys.max() + 5, max(0, xs.min() - 4), xs.max() + 5; f = fu[y0:y1, x0:x1]
                v = _seguir(lab[y0:y1, x0:x1], f, a[y0:y1, x0:x1], libre[y0:y1, x0:x1], 2 * r + 1, lab.shape); puesto[i] = (v, x0, y0, a); v = pintar(v, est["pal"], e, (x, y, W, H), x0, y0)
                sal[i] = v if v.min() < 250 else None
            elif libre.sum() < max(12, .01 * a.sum()): sal[i] = "tapada"
        cubre[a] = 1; zonas[i] = a if isinstance(sal[i], str) else None
    # un recorte que no se ve toma el color de la parte de su misma pieza que tiene debajo
    for i, a in enumerate(zonas):
        if a is None or len(capas[i]) < 5: continue
        j = max((j for j in puesto if len(capas[j]) > 4 and capas[j][4] == capas[i][4]), key=lambda j: (puesto[j][3] & a).sum(), default=None)
        if j is None or not (puesto[j][3] & a).any(): continue
        l, x0, y0, _ = puesto[j]; al, x, y = capas[i][:3]; v = pintar(l, est["pal"], e, (x, y, al.shape[1], al.shape[0]), x0, y0); sal[i] = v if v.min() < 250 else None
    return sal


# ---------- PSD ya hechos

def es_color(l):
    """Capa recortada en Multiplicar que lleva color (no solo grises)."""
    if not l.clipping or l.kind != "pixel" or l.blend_mode.name != "MULTIPLY": return False
    if l.name.startswith(("Cor ", "Color ")): return True
    im = l.topil()
    if im is None: return False
    v = np.asarray(im.convert("RGBA"))[::3, ::3]; v = v[v[..., 3] > 60][:, :3].astype(int); return len(v) > 0 and (v.max(1) - v.min(1) > 24).mean() > .05


def viejos(psd): return [l for l in psd.descendants() if es_color(l)]


def iguales(psd):
    """Las capas «Color …» en modo Normal que puso este programa con la imagen de Gemini tal cual."""
    sal = []
    def ve(g):
        for p in pilas(g):
            if p[0].is_group(): ve(p[0])
            sal.extend(q for q in p[1:] if q.kind == "pixel" and q.blend_mode.name == "NORMAL" and q.bbox == p[0].bbox and q.name.strip() in ("Cor " + p[0].name.strip(), "Color " + p[0].name.strip()))
    ve(psd); return sal


def _alfa(l, tam):
    """Transparencia de la capa con su mascara. (alfa, x, y)"""
    a = l.topil().convert("RGBA").getchannel("A"); k = l.mask if l.has_mask() else None
    if k is not None and not k.disabled:
        m = Image.new("L", a.size, k.background_color); t = k.topil()
        if t is not None: m.paste(t.convert("L"), (k.left - l.left, k.top - l.top))
        a = Image.fromarray(np.uint8(np.asarray(a).astype(np.uint16) * np.asarray(m) // 255))
    return np.asarray(a), l.left, l.top


def poner(datos, est, quitar=(), plasmar=False):
    """Agrega el color a cada capa visible: una capa recortada en Multiplicar, o pintado en sus pixeles. (psd, cuantas, sin pintar, tapadas)"""
    from psd_tools import PSDImage
    from psd_tools.constants import BlendMode
    psd = PSDImage.open(io.BytesIO(datos)); tam = psd.size; ver = psd._record.header.version; faltan = 0; antes = viejos(psd) + iguales(psd); negras = viejas(psd); hojas = []; cual = "foto" in est
    def junta(ps, lleva):
        for p in ps:
            l = p[0]
            if not l.visible: continue
            if l.is_group(): junta(pilas(l), lleva); continue
            if l.kind not in ("pixel", "smartobject", "type", "shape") or l.clipping or l.blend_mode.name != "NORMAL" or l.topil() is None: continue
            hojas.append((p, lleva))
    for i, p in enumerate(nodos(psd)): junta([p], i not in quitar)
    def dibujo(p):
        l = p[0]; W, H = tam
        if len(p) == 1: return np.asarray(l.topil().convert("RGB"))
        v = np.array(l.topil().convert("RGB")); q = aplanar(p, tam, antes + negras)[..., :3]; a, b = max(0, l.left), max(0, l.top); t = q[b:max(0, l.bottom), a:max(0, l.right)]; v[b - l.top:b - l.top + t.shape[0], a - l.left:a - l.left + t.shape[1]] = t; return v
    cs = por_capa(est, [(*_alfa(p[0], tam), lleva) for p, lleva in hojas], [dibujo(p) if lleva else None for p, lleva in hojas] if cual else None); n = 0; tapadas = []
    for (p, lleva), c in zip(hojas, cs):
        l = p[0]
        if not lleva: continue
        for v in [q for q in p if any(q is v for v in antes)]: v.parent.remove(v); p = [q for q in p if q is not v]      # el color anterior se cambia por el nuevo
        if isinstance(c, str): tapadas.append(l.name.strip()); continue
        if c is None: continue
        n += 1
        if plasmar and all(q.kind == "pixel" and (not cual or q.blend_mode.name == "NORMAL" or any(q is k for k in negras)) for q in p):
            for q in p:
                if q.blend_mode.name != "NORMAL" or any(q is k for k in negras): continue
                w, h = q.width, q.height; f = np.full((h, w, 3), 255, np.uint8); va = np.zeros((h, w), bool); x, y = q.left - l.left, q.top - l.top; a, b = max(0, x), max(0, y); t = c[b:max(0, y + h), a:max(0, x + w)]; f[b - y:b - y + t.shape[0], a - x:a - x + t.shape[1]] = t; va[b - y:b - y + t.shape[0], a - x:a - x + t.shape[1]] = True
                for info, ch in zip(q._record.channel_info, q._channels):
                    k = int(info.id)
                    if k not in (0, 1, 2): continue
                    tp = ">u2" if psd.depth == 16 else np.uint8; v = np.frombuffer(ch.get_data(w, h, psd.depth, ver), tp).reshape(h, w)
                    ch.set_data((np.where(va, f[..., k].astype(tp) * (257 if psd.depth == 16 else 1), v).astype(tp) if cual else np.round(v * (f[..., k] / np.float32(255))).astype(tp)).tobytes(), w, h, psd.depth, ver); info.length = len(ch.data) + 2
            continue
        faltan += plasmar; g = p[-1].parent
        k = psd.create_pixel_layer(Image.fromarray(c).convert("RGBA"), name="Cor " + l.name.strip(), left=l.left, top=l.top); k.blend_mode = BlendMode.NORMAL if cual else BlendMode.MULTIPLY; k.clipping = True
        ult = [q for q in p if not any(q is s for s in negras)][-1] if cual else p[-1]      # la sombra general sigue encima
        psd.remove(k); g.insert([q is ult for q in g].index(True) + 1, k)
    return psd, n, faltan, tapadas
