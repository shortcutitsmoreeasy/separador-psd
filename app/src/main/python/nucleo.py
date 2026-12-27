"""Separa un personaje sin fondo en pocas partes a partir de un trazo por parte."""
import numpy as np, cv2
from scipy import ndimage as ndi
from hoja import igualar_tono
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

TRABAJO = 720  # lado mayor al que se calcula el reparto


def _gris(rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255
    return rgba[..., :3].astype(np.float32) * a + 255 * (1 - a)


def _grafo(rgb, dentro):
    """Vecinos en 8 direcciones; cruzar una linea o cambiar de tono cuesta caro."""
    h, w = dentro.shape
    idx = -np.ones((h, w), np.int32)
    idx[dentro] = np.arange(dentro.sum())
    lab = cv2.cvtColor(np.uint8(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    tinta = np.clip((cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((7, 7))) - L) / 110, 0, 1)
    F, C, filas = [], [], []
    for dy, dx, d in ((0, 1, 1.), (1, 0, 1.), (1, 1, 1.414), (1, -1, 1.414)):
        y0, y1 = 0, h - dy
        x0, x1 = (0, w - dx) if dx >= 0 else (1, w)
        A = (slice(y0, y1), slice(x0, x1)); B = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
        ok = (idx[A] >= 0) & (idx[B] >= 0)
        dif = np.abs(lab[A] - lab[B]).sum(-1) / 60
        c = d * (1 + 14 * dif + 22 * np.maximum(tinta[A], tinta[B]))
        F.append(idx[A][ok]); C.append(idx[B][ok]); filas.append(c[ok])
    n = int(dentro.sum())
    g = coo_matrix((np.concatenate(filas), (np.concatenate(F), np.concatenate(C))), shape=(n, n)).tocsr()
    return g, idx


class Personaje:
    def __init__(self, rgba):
        self.rgba = rgba
        self.H, self.W = rgba.shape[:2]
        self.e = min(1., TRABAJO / max(self.H, self.W))
        self.h, self.w = max(1, round(self.H * self.e)), max(1, round(self.W * self.e))
        self.chico = cv2.resize(_gris(rgba), (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.dentro = cv2.resize(rgba[..., 3], (self.w, self.h), interpolation=cv2.INTER_AREA) > 40
        self.g, self.idx = _grafo(self.chico, self.dentro)

    def repartir(self, semillas):
        """semillas: uint8 (h,w), 0 = nada, 1..n = parte. Devuelve etiquetas chicas."""
        s = np.where(self.dentro, semillas, 0)
        nodos = self.idx[s > 0]; val = s[s > 0]
        out = np.zeros_like(s)
        if not len(nodos):
            return out
        # Solo hace falta partir del borde de cada semilla. El SciPy de Android (1.8.1) tarda
        # el cuadrado de la cantidad de puntos de partida y con las piezas de la hoja no terminaba.
        k3 = np.ones((3, 3), np.uint8)
        borde = (cv2.erode(s, k3) != s) | (cv2.dilate(s, k3) != s) if len(nodos) > 2000 else s > 0
        inicio = self.idx[(s > 0) & borde]
        if not len(inicio): inicio = nodos
        _, _, src = dijkstra(self.g, directed=False, indices=inicio, min_only=True, return_predecessors=True)
        tabla = np.zeros(self.g.shape[0] + 1, np.uint8); tabla[nodos] = val
        r = np.where(src >= 0, tabla[np.maximum(src, 0)], 0)
        out[self.dentro] = r
        out[s > 0] = s[s > 0]
        if (out[self.dentro] == 0).any():  # islas sueltas: a la parte mas cercana
            _, (iy, ix) = ndi.distance_transform_edt(out == 0, return_indices=True)
            out = np.where(self.dentro, out[iy, ix], 0)
        return self._limpiar(out, s)

    def _limpiar(self, out, s):
        """Quita motas: solo conserva trozos tocados por un trazo o grandes."""
        sal = out.copy()
        for k in np.unique(out[out > 0]):
            lb, n = ndi.label(out == k)
            if n < 2: continue
            tam = np.bincount(lb.ravel()); toc = np.unique(lb[s == k])
            for i in range(1, n + 1):
                if i not in toc and tam[i] < 60: sal[lb == i] = 0
        _, (iy, ix) = ndi.distance_transform_edt(sal == 0, return_indices=True)
        return np.where(self.dentro, sal[iy, ix], 0).astype(np.uint8)

    def afinar(self, chicas):
        """Lleva el reparto a tamano completo pegando el borde a la linea."""
        H, W = self.H, self.W
        alfa = self.rgba[..., 3] > 0
        g = cv2.resize(chicas, (W, H), interpolation=cv2.INTER_NEAREST)
        r = max(2, int(round(1.6 / self.e)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        borde = (cv2.dilate(g, ker) != cv2.erode(g, ker))
        m = np.where(borde | (g == 0), 0, g).astype(np.int32)
        fondo = cv2.erode((~alfa).astype(np.uint8), ker) > 0
        m[fondo] = 255
        img = cv2.GaussianBlur(np.uint8(_gris(self.rgba)), (3, 3), 0)
        cv2.watershed(img, m)
        m[(m == 255) | (m < 0)] = 0
        if (m > 0).any():
            _, (iy, ix) = ndi.distance_transform_edt(m == 0, return_indices=True)
            m = m[iy, ix]
        return np.where(alfa, m, 0).astype(np.uint8)

    def _linea_arriba(self, lab, orden):
        """La linea de tinta entre dos partes se queda con la que va encima."""
        L = cv2.cvtColor(np.uint8(_gris(self.rgba)), cv2.COLOR_RGB2GRAY)
        r = max(2, int(round(max(self.H, self.W) / 450)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1))
        tinta = cv2.morphologyEx(L, cv2.MORPH_CLOSE, ker).astype(int) - L > 55
        k3 = np.ones((3, 3), np.uint8)
        sal = lab.copy()
        for i, k in enumerate(orden):
            abajo = np.isin(sal, orden[:i]) & tinta
            m = (sal == k).astype(np.uint8)
            for _ in range(r):
                m = np.where((cv2.dilate(m, k3) > 0) & abajo, 1, m).astype(np.uint8)
            sal[m > 0] = k
        return sal

    def _tono_vecino(self, col, p, N):
        """Color plano que domina junto a cada pixel; ignora lineas y tramas."""
        h, w = p.shape
        e = self.e if self.e < 1 else 1.
        t = (max(2, round(w * e)), max(2, round(h * e)))
        pm = cv2.resize(p.astype(np.float32), t, interpolation=cv2.INTER_AREA)
        ch = cv2.resize(col * p[..., None].astype(np.float32), t, interpolation=cv2.INTER_AREA) / (pm[..., None] + 1e-4)
        ok = pm > .6
        if ok.sum() < 20: ok = pm > 0
        # mediana local: borra lineas finas antes de buscar los tonos
        lleno = np.where(ok[..., None], ch, 0)
        _, (iy, ix) = ndi.distance_transform_edt(~ok, return_indices=True)
        lleno = cv2.medianBlur(np.uint8(np.clip(lleno[iy, ix], 0, 255)), 7).astype(np.float32)
        X = lleno[ok]; n = min(5, len(X))
        cv2.setRNGSeed(1)
        _, lb, cen = cv2.kmeans(X, n, None, (3, 30, .5), 2, cv2.KMEANS_PP_CENTERS)
        cual = -np.ones(ok.shape, int); cual[ok] = lb.ravel()
        s = max(3., N * e * .5)
        v = np.stack([cv2.GaussianBlur((cual == i).astype(np.float32), (0, 0), s) for i in range(n)], -1)
        parte = np.bincount(lb.ravel(), minlength=n) / len(X)
        v *= np.where((cen.mean(1) < 60) & (parte < .5), .25, 1)  # ribetes y contornos negros pesan poco
        mejor = v.argmax(-1); hay = v.max(-1) > 1e-3
        if hay.any() and not hay.all():
            _, (iy, ix) = ndi.distance_transform_edt(~hay, return_indices=True); mejor = mejor[iy, ix]
        rel = cv2.GaussianBlur(cen[mejor].astype(np.float32), (0, 0), 1.2)
        return cv2.resize(rel, (w, h), interpolation=cv2.INTER_LINEAR)

    def capas(self, lab, orden, relleno=0.04, rec=None, margen=(0, 0, 0, 0), llenar={}, alcances={}):
        """orden: de abajo hacia arriba. Devuelve [(parte, RGBA, x, y)] recortadas."""
        mi, mt, md, mb = margen
        orden = [k for k in orden if (lab == k).any() or (rec is not None and k in rec.partes)]
        lab = self._linea_arriba(lab, orden)
        alfa = self.rgba[..., 3]; rgb = self.rgba[..., :3]
        N = int(round(relleno * max(self.H, self.W)))
        nuevo = None
        if any(margen):    # lienzo ampliado: alrededor solo existe lo que dibujo la hoja
            z = ((mt, mb), (mi, md)); nuevo = rec.zona(margen)
            lab = np.pad(lab, z); alfa = np.pad(alfa, z); rgb = np.pad(rgb, z + ((0, 0),))
        HH, WW = lab.shape
        res = []
        for i, k in enumerate(orden):
            propia = lab == k
            ys, xs = np.nonzero(propia)
            caja = [int(xs.min()) - N, int(ys.min()) - N, int(xs.max()) + N, int(ys.max()) + N] if len(xs) else None
            if rec is not None and k in rec.partes:
                a, b, c, d = rec.limites(k); q = N // 2 + int(.03 * max(self.H, self.W))
                d = [a + mi - q, b + mt - q, c + mi + q, d + mt + q]
                caja = d if caja is None else [min(caja[0], d[0]), min(caja[1], d[1]), max(caja[2], d[2]), max(caja[3], d[3])]
            x0, y0, x1, y1 = max(0, caja[0] - 4), max(0, caja[1] - 4), min(WW, caja[2] + 5), min(HH, caja[3] + 5)
            if x1 <= x0 or y1 <= y0: continue
            c = (slice(y0, y1), slice(x0, x1))
            p = propia[c]; al = alfa[c].astype(np.float32); col = rgb[c].astype(np.float32)
            encima = np.isin(lab[c], orden[i + 1:])
            extra = np.zeros_like(p); dib = None
            fuera = nuevo[c] if nuevo is not None else None
            if rec is not None and k in rec.partes and (encima.any() or fuera is not None):
                dib = rec.fuente(k, x0 - mi, y0 - mt, x1 - x0, y1 - y0)
                visto = p & (dib[..., 3] > 200) & (al > 250)
                dib[..., :3] = igualar_tono(dib[..., :3], rgb[c], visto)
                hay = encima & (al > 0) & (dib[..., 3] > 128)
                d = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5)
                extra = hay | (encima & (al > 250) & (d <= max(3, N * .15)) & p.any())
                # huecos que Gemini deja donde iba un brazo
                todo = p | extra; lb, n = ndi.label(encima & (al > 250) & ~todo)
                for j, f in enumerate(ndi.find_objects(lb), 1):
                    if any(u.start == 0 or u.stop == t for u, t in zip(f, lb.shape)): continue
                    f = tuple(slice(max(0, u.start - 3), u.stop + 3) for u in f); h = lb[f] == j
                    if not 30 < h.sum() < .12 * todo.sum(): continue
                    aro = (cv2.dilate(h.astype(np.uint8), np.ones((5, 5))) > 0) & ~h
                    if todo[f][aro].mean() < .6: continue
                    aro = (cv2.dilate(h.astype(np.uint8), np.ones((31, 31))) > 0) & todo[f] & ~(cv2.dilate(h.astype(np.uint8), np.ones((9, 9))) > 0)
                    if not aro.any(): continue
                    tono = np.median(np.where(p[f][..., None], col[f], dib[f][..., :3])[aro], 0)
                    extra[f] |= h; zona = cv2.dilate(h.astype(np.uint8), np.ones((9, 9))) > 0; dib[f][zona & ~p[f]] = (*tono, 255)
            elif encima.any():
                d = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5)
                alcance = alcances.get(k, max(N, 2))          # 2 px minimo para que no se vea costura
                extra = encima & (al > 250) & (d <= alcance)
                if N > 2 and k not in alcances: extra |= encima & (al > 250) & ndi.binary_fill_holes(p)
                if k in llenar: extra |= encima & (al > 250) & np.isin(lab[c], list(llenar[k]))   # cara limpia detras de ojos y boca
            if extra.any() and (p & (al > 250)).any():
                rel = self._tono_vecino(col, p & (al > 250), N)
                if k in llenar:      # piel lisa y pareja, sin copiar sombras sueltas
                    v = col[p & (al > 250)]; g = v.mean(1).astype(int); t = int(np.argmax(np.convolve(np.bincount(g, minlength=256), np.ones(9), "same")))
                    liso = np.isin(lab[c], list(llenar[k])); rel[liso] = np.median(v[np.abs(g - t) <= 6], 0)
                if dib is not None: rel = np.where(dib[..., 3:] > 128, dib[..., :3].astype(np.float32), rel)
                col = np.where(extra[..., None], rel, col)
            elif extra.any(): col = np.where(extra[..., None], dib[..., :3].astype(np.float32), col)
            m = (p | extra).astype(np.float32)
            # borde suave solo hacia otras partes; la silueta conserva su transparencia
            suave = np.minimum(1, cv2.GaussianBlur(m, (0, 0), .8) * 1.0)
            vecino = cv2.dilate((np.isin(lab[c], orden[:i])).astype(np.uint8), np.ones((5, 5))) > 0
            a = np.where(vecino & (al > 0), suave * m, m) * al
            if fuera is not None and dib is not None:
                col = np.where(fuera[..., None], dib[..., :3], col); a = np.where(fuera, dib[..., 3], a)
            out = np.dstack([np.clip(col, 0, 255), a]).round().astype(np.uint8)
            res.append((k, out, int(x0) - mi, int(y0) - mt))
        return res

    def cortar(self, trazos, resto, ojos=(), orden=None):
        """Mascara de cada parte (0..255), hecha solo con sus propios trazos: dos partes pueden compartir una zona.
        Cada trazo: k, p (puntos), g (grosor), lazo (si encierra), limpio (sin ayudas), quita (resta en vez de sumar).
        ojos: [(arriba, pupila, abajo)]; con encerrar la pupila, los parpados salen solos.
        orden: de abajo hacia arriba; con el, la linea entre dos partes cortadas con ayuda se va con la de encima."""
        llave = str((trazos, resto, ojos, orden))
        if self.__dict__.get("ultimo", (None,))[0] == llave: return self.ultimo[1]
        H, W = self.H, self.W; hay = self.rgba[..., 3] > 0; con = [t for t in trazos if not t.get("limpio") and not t.get("quita")]
        s = np.zeros((self.h, self.w), np.uint8)      # los trazos con ayuda se reparten la pieza entre todos
        for t in con:
            if t.get("lazo"): continue
            q = np.round(np.array(t["p"], float).reshape(-1, 2) * self.e).astype(np.int32); g = max(1, round(t["g"] * self.e))
            cv2.polylines(s, [q], False, int(t["k"]), g)
            if len(q) == 1: cv2.circle(s, tuple(int(v) for v in q[0]), max(1, g // 2), int(t["k"]), -1)
        s[~self.dentro] = 0; lab = None
        if s.any():
            lab = self._guarda(("trazos", str([t for t in con if not t.get("lazo")]), str(orden)), lambda: self._reparto(s, orden))
        sal, lleno = {}, np.zeros((H, W), np.float32)
        ks = [int(k) for k in dict.fromkeys(t["k"] for t in trazos)]
        for k in [k for k in ks if k != resto] + [resto]:
            m = np.zeros((H, W), np.float32) if lab is None else (self._suave(lab == k) if k != resto else (lab == resto).astype(np.float32))
            if k == resto: m = np.minimum(m if lab is not None else 1, np.clip(1 - lleno, 0, 1)).astype(np.float32)
            lz = [t["p"] for t in con if t.get("lazo") and int(t["k"]) == k and len(t["p"]) > 2]
            if lz:
                arriba = orden is None or k == resto or resto not in orden or k not in orden or orden.index(k) > orden.index(resto)
                m = np.maximum(m, self._guarda(("lazo", str(lz), None if orden is None else arriba), lambda: self._lazo(lz, orden is not None, arriba)))
            for t in trazos:
                if int(t["k"]) != k or not (t.get("limpio") or t.get("quita")): continue
                c = trazado(t, W, H)
                if c is None: continue
                v, x, y = c; z = np.s_[y:y + v.shape[0], x:x + v.shape[1]]
                m[z] = m[z] * (1 - v) if t.get("quita") else np.maximum(m[z], v)
            m[~hay] = 0; sal[k] = np.round(m * 255).astype(np.uint8)
            if k != resto: lleno += m
        for o in ojos: self._ojo(sal, resto, *o)
        self.ultimo = (llave, sal); return sal

    def _guarda(self, llave, hace):
        """Recuerda los cortes con ayuda, que tardan: al cambiar una parte no se repiten las demas."""
        c = self.__dict__.setdefault("cache", {})
        if llave in c: c[llave] = c.pop(llave)
        else:
            c[llave] = hace()
            while len(c) > 16: c.pop(next(iter(c)))
        return c[llave]

    def _reparto(self, s, orden):
        lab = self.afinar(self.repartir(s)); return self._linea_arriba(lab, [k for k in orden if (lab == k).any()]) if orden else lab

    def _lazo(self, ps, final, arriba):
        """Lo encerrado con ayuda: se pega a la linea del dibujo."""
        z = np.zeros((self.H, self.W), np.uint8)
        for p in ps: cv2.fillPoly(z, [np.round(np.array(p, float)).astype(np.int32)], 1)
        hay = self.rgba[..., 3] > 0; lab = self._iman(self._escapados(np.where(hay, 1 + z, 0).astype(np.uint8), 1))
        if final: lab = self._linea_arriba(lab, [1, 2] if arriba else [2, 1])
        return self._suave(lab == 2)

    def _suave(self, m):
        """Orilla suave hacia el resto del dibujo; la silueta no se toca."""
        m = m.astype(np.float32); hay = (self.rgba[..., 3] > 0).astype(np.float32)
        return m * np.minimum(1, cv2.GaussianBlur(m, (0, 0), .8) / np.maximum(cv2.GaussianBlur(hay, (0, 0), .8), 1e-3))

    def _ojo(self, sal, resto, arriba, pupila, abajo):
        """Parpados automaticos: salen de lo que era del rostro alrededor de la pupila."""
        if pupila not in sal: return
        lab = np.full((self.H, self.W), 0, np.uint8); lab[sal[resto] >= 128] = resto
        for k, m in sal.items():
            if k != resto: lab[m >= 128] = k
        lab[sal[pupila] >= 128] = pupila; faltan = [k for k in (arriba, abajo) if k not in sal]; self._parpados(lab, resto, arriba, pupila, abajo)
        for k in faltan:
            z = cv2.dilate((lab == k).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; sal[k] = np.where(z, sal[resto], 0).astype(np.uint8); sal[resto] = np.where(z, 0, sal[resto]).astype(np.uint8)

    def capas_libres(self, masc, orden, alcances={}, llenar={}):
        """Una capa por parte, cada una con su propia mascara. orden: de abajo hacia arriba.
        alcances: {parte: pixeles que sigue por debajo de las de encima, con color inventado}; las demas quedan justo como se trazaron.
        llenar: {parte: [partes que la tapan y detras de las que va lisa]}. Devuelve [(parte, RGBA, x, y)]"""
        orden = [k for k in orden if k in masc and (masc[k] > 0).any()]; al = self.rgba[..., 3]; rgb = self.rgba[..., :3]; res = []
        for i, k in enumerate(orden):
            N = int(round(alcances.get(k, 0))); ll = [j for j in llenar.get(k, ()) if j in masc]; ys, xs = np.nonzero(masc[k] > 0); q = N + 4
            x0, y0, x1, y1 = int(xs.min()) - q, int(ys.min()) - q, int(xs.max()) + q, int(ys.max()) + q
            for j in ll:
                b, a = np.nonzero(masc[j] > 0)
                if len(a): x0, y0, x1, y1 = min(x0, int(a.min())), min(y0, int(b.min())), max(x1, int(a.max())), max(y1, int(b.max()))
            c = np.s_[max(0, y0):y1 + 1, max(0, x0):x1 + 1]; m = masc[k][c] / np.float32(255); e = np.max([masc[j][c] for j in orden[i + 1:]] or [np.zeros_like(masc[k][c])], 0); A = al[c]; col = rgb[c].astype(np.float32); p = m > 0
            orilla = (m > 0) & (m < 1) & (e > 0) & (e < 255); m[orilla] = 1      # orilla compartida: la de abajo va entera para que no quede una rendija
            extra = np.zeros(p.shape, bool); detras = np.zeros(p.shape, bool)
            for j in ll: detras |= masc[j][c] > 0
            if N or ll:
                tapa = (e > 0) & (A > 250) & ~p
                if N:
                    extra = tapa & (cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5) <= N)
                    if ll or N > .02 * max(self.H, self.W): extra |= tapa & ndi.binary_fill_holes(p)
                extra |= tapa & detras
            limpiar = p & detras & (e > 0); extra |= limpiar
            if extra.any() and (p & (A > 250)).any():
                rel = self._tono_vecino(col, p & (A > 250), max(N, 2))
                if ll:      # piel lisa y pareja, sin copiar sombras sueltas
                    v = col[p & (A > 250)]; g = v.mean(1).astype(int); t = int(np.argmax(np.convolve(np.bincount(g, minlength=256), np.ones(9), "same"))); rel[detras] = np.median(v[np.abs(g - t) <= 6], 0)
                col = np.where(extra[..., None], rel, col); m[extra & ~limpiar] = 1      # detras de ojos y boca no quedan restos de linea
            res.append((k, np.dstack([np.clip(col, 0, 255), m * A]).round().astype(np.uint8), c[1].start, c[0].start))
        return res

    def _escapados(self, lab, resto):
        """Pedacitos que quedaron fuera al encerrar: se van con la parte que tocan."""
        lb, n = ndi.label(lab == resto, np.ones((3, 3)))
        if n > 1:
            tam = np.bincount(lb.ravel())[1:]
            for i, c in enumerate(ndi.find_objects(lb), 1):
                if tam[i - 1] > .08 * tam.max(): continue
                c = tuple(slice(max(0, q.start - 2), q.stop + 2) for q in c); m = lb[c] == i
                v = lab[c][(cv2.dilate(m.astype(np.uint8), np.ones((5, 5))) > 0) & ~m]; v = v[(v > 0) & (v != resto)]
                if len(v): lab[c][m] = np.bincount(v).argmax()
        return lab

    def _iman(self, lab):
        """Acerca el corte hecho a pulso a la linea dibujada mas proxima; sin lineas se queda donde estaba."""
        ch = cv2.resize(lab, (self.w, self.h), interpolation=cv2.INTER_NEAREST); ch[~self.dentro] = 0; s = ch.copy()
        _, (iy, ix) = ndi.distance_transform_edt(ch == 0, return_indices=True); todo = ch[iy, ix]   # la silueta no cuenta como corte
        for k in np.unique(ch[ch > 0]):
            m = ch == k; w = min(.014 * max(self.h, self.w), .13 * np.sqrt(m.sum()))
            s[m & (ndi.distance_transform_edt(todo == k) <= w)] = 0
        for k in np.unique(ch[ch > 0]):
            if not (s == k).any(): return lab
        return self.afinar(self.repartir(s))

    def _parpados(self, lab, resto, arriba, pupila, abajo):
        """Parches de piel encima y debajo del ojo, como los arma un animador: cada uno llega hasta el borde del ojo."""
        P = lab == pupila; ys, xs = np.nonzero(P)
        if len(xs) < 30: return
        a, b = xs <= np.percentile(xs, 2), xs >= np.percentile(xs, 98)
        A, B = np.array([xs[a].mean(), ys[a].mean()]), np.array([xs[b].mean(), ys[b].mean()])
        g = np.clip(np.arctan2(*(B - A)[::-1]), -.7, .7); c, se = np.cos(g), np.sin(g); cx, cy = (A + B) / 2
        yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]].astype(np.float32)
        u, v = (xx - cx) * c + (yy - cy) * se, -(xx - cx) * se + (yy - cy) * c
        ancho = np.abs(u[P]).max() * 1.2; alto = v[P].max() - v[P].min()
        # arriba sobra piel: al bajar el parpado hasta cerrar, el parche sigue tapando la pupila completa
        sube, baja = max(0, -v[P].min()) + max(1.25 * alto + .07 * max(lab.shape), .5 * ancho), max(0, v[P].max()) + max(.7 * alto, .3 * ancho)
        # el contorno de la cara y las orejas se quedan quietos
        al = np.pad((self.rgba[..., 3] > 128).astype(np.uint8), 1); orilla = cv2.distanceTransform(al, cv2.DIST_L2, 5)[1:-1, 1:-1]
        for k, z in ((arriba, (v < 0) & ((u / ancho) ** 6 + (v / sube) ** 6 < 1)), (abajo, (v >= 0) & ((u / ancho) ** 4 + (v / baja) ** 4 < 1))):
            if (lab == k).any(): continue
            z &= orilla > .014 * max(lab.shape)
            if k == arriba:     # todo lo que el parpado recorre al cerrarse tiene que llevar piel
                f = int(.1 * alto) + 2; z |= (cv2.dilate(P.astype(np.uint8), np.ones((int(1.3 * alto) + 1, 2 * f + 1), np.uint8), anchor=(f, 0)) > 0) & (v < 0) & (orilla > .009 * max(lab.shape))
            lab[z & (lab == resto)] = k


def cobertura(p, W, H):
    """Que parte de cada pixel (0..1) queda dentro del contorno p. (valores, x, y) de la zona que ocupa, o None."""
    p = np.asarray(p, np.float64).reshape(-1, 2); x0, y0 = np.maximum(0, np.floor(p.min(0)).astype(int) - 1); x1, y1 = np.minimum((W, H), np.ceil(p.max(0)).astype(int) + 2)
    if x1 <= x0 or y1 <= y0: return None
    n = 4; sal = np.zeros((y1 - y0, x1 - x0), np.float32)
    for y in range(int(y0), int(y1), 400):      # por franjas, para no gastar memoria con dibujos grandes
        h = min(400, int(y1) - y); z = np.zeros((h * n, int(x1 - x0) * n), np.uint8)
        cv2.fillPoly(z, [np.round(((p - (x0, y)) * n - .5) * 16).astype(np.int32)], 255, shift=4)
        sal[y - y0:y - y0 + h] = cv2.resize(z, (int(x1 - x0), h), interpolation=cv2.INTER_AREA) / np.float32(255)
    return sal, int(x0), int(y0)


def trazado(t, W, H):
    """Lo que cubre exactamente un corte limpio: el interior del contorno, o el ancho del trazo."""
    q = np.asarray(t["p"], np.float64).reshape(-1, 2)
    if t.get("lazo"): return cobertura(q, W, H) if len(q) > 2 else None
    r = max(.5, t["g"] / 2); x0, y0 = np.maximum(0, np.floor(q.min(0) - r).astype(int) - 1); x1, y1 = np.minimum((W, H), np.ceil(q.max(0) + r).astype(int) + 2)
    if x1 <= x0 or y1 <= y0: return None
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    n = 2 if (x1 - x0) * (y1 - y0) > 4e6 else 4; z = np.zeros(((y1 - y0) * n, (x1 - x0) * n), np.uint8); q = np.round(((q - (x0, y0)) * n - .5) * 16).astype(np.int32)
    cv2.polylines(z, [q], False, 255, max(1, round(2 * r * n)), shift=4)
    for v in (q if len(q) == 1 else q[[0, -1]]): cv2.circle(z, tuple(int(c) for c in v), round(r * n * 16), 255, -1, shift=4)
    return cv2.resize(z, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) / np.float32(255), x0, y0


def solo_tinta(im):
    """Deja las lineas y lo que encierran (dientes, lengua) y vuelve transparente la piel."""
    L = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32); al = im[..., 3]; ok = al > 128
    if ok.sum() < 30: return im
    t = int(np.argmax(np.convolve(np.bincount(L[ok].astype(int), minlength=256), np.ones(9), "same")))
    if t < 150: return im
    d = np.clip((t - L - 12) / max(40, t - 70), 0, 1) * (al / 255); cerrado = ndi.binary_fill_holes(d > .45)
    if cerrado.sum() < .005 * ok.sum(): return im
    nuc = cv2.erode(cerrado.astype(np.uint8), np.ones((3, 3))) > 0; out = im.copy().astype(np.float32)
    claro = ~nuc; out[..., :3][claro] = np.clip((out[..., :3] - (1 - d[..., None]) * t) / np.maximum(d[..., None], .05), 0, 255)[claro]
    out[..., 3] = np.where(nuc, al, d * 255); return out.round().astype(np.uint8)
