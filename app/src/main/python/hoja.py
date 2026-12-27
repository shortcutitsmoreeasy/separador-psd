"""Hoja de piezas (hecha en Gemini) -> cada pieza en su lugar sobre el original."""
import numpy as np, cv2
from scipy import ndimage as ndi


def _sobre_blanco(rgba):
    a = rgba[..., 3:].astype(np.float32) / 255
    return np.uint8(rgba[..., :3] * a + 255 * (1 - a))


def _despegar(c, minimo):
    """Parte en dos una isla por su cuello mas angosto. (ancho del cuello, mascaras) o None."""
    a = c[..., 3] > 60; e = min(1., 420 / max(a.shape)); t = (max(1, round(a.shape[1] * e)), max(1, round(a.shape[0] * e)))
    m = np.pad(cv2.resize(a.astype(np.float32), t, interpolation=cv2.INTER_AREA) > .5, 2); d = ndi.distance_transform_edt(ndi.binary_fill_holes(m)); total = m.sum()
    for u in np.arange(.5, d.max() * .6, .5):
        lb, n = ndi.label(d > u)
        if n < 2: continue
        # cada lado tiene que ser una pieza de verdad: se mide ya recrecido, no adelgazado
        _, (iy, ix) = ndi.distance_transform_edt(lb == 0, return_indices=True); lleno = np.where(m, lb[iy, ix], 0)
        tam = np.bincount(lleno.ravel(), minlength=n + 1)[1:]; g = np.argsort(-tam)[:2] + 1
        if tam[g[1] - 1] < max(.12 * total, minimo * e * e): continue
        marca = np.zeros(m.shape, np.int32); marca[~m] = 3
        for i in (0, 1): marca[lb == g[i]] = i + 1
        ws = cv2.watershed(np.repeat(np.uint8(255 - np.clip(d * 255 / d.max(), 0, 255))[..., None], 3, 2), marca)[2:-2, 2:-2]
        _, (iy, ix) = ndi.distance_transform_edt((ws != 1) & (ws != 2), return_indices=True)
        g = cv2.resize(ws[iy, ix].astype(np.uint8), a.shape[::-1], interpolation=cv2.INTER_NEAREST)
        return 2 * u / e, [(g == i) & (c[..., 3] > 0) for i in (1, 2)]
    return None


def piezas(rgba, minimo=.0018, esperadas=0):
    """Recorta las islas de la hoja, en orden de lectura. [(recorte RGBA, x, y)]"""
    H, W = rgba.shape[:2]
    m = (rgba[..., 3] > 60).astype(np.uint8)
    r = max(1, round(max(H, W) / 500))
    lb, n = ndi.label(cv2.dilate(m, np.ones((2 * r + 1,) * 2, np.uint8)))
    res = []
    for i, s in enumerate(ndi.find_objects(lb), 1):
        mio = (lb[s] == i) & (m[s] > 0)
        if mio.sum() < minimo * H * W: continue      # motas y marcas de agua chicas
        c = rgba[s].copy(); c[lb[s] != i] = 0
        res.append([c, s[1].start, s[0].start])
    # Gemini a veces deja piezas tocandose: si faltan, se separan por donde menos se tocan
    while 1 < len(res) < esperadas:
        op = [(q[0], i, q[1]) for i, q in ((i, _despegar(p[0], minimo * H * W)) for i, p in enumerate(res)) if q]
        if not op: break
        ancho, i, ms = min(op, key=lambda q: q[0])
        if ancho > .12 * max(H, W): break
        c, x, y = res.pop(i)
        for q in ms:
            ys, xs = np.nonzero(q); f = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; n_ = c[f].copy(); n_[~q[f]] = 0
            res.append([n_, x + int(xs.min()), y + int(ys.min())])
    # renglones: dos piezas van juntas si comparten mas de la mitad del alto de la mas baja
    res.sort(key=lambda p: p[2] + p[0].shape[0] / 2); filas = []
    def juntas(p, q):
        h, g = p[0].shape[0], q[0].shape[0]
        return min(p[2] + h, q[2] + g) - max(p[2], q[2]) > .5 * min(h, g)
    for p in res:
        if filas and sum(juntas(p, q) for q in filas[-1]) * 2 > len(filas[-1]): filas[-1].append(p)
        else: filas.append([p])
    return [p for f in filas for p in sorted(f, key=lambda p: p[1] + p[0].shape[1] / 2)]


class Acomodador:
    LADO = 1100

    def __init__(self, original):
        self.o = original
        self.e = min(1., self.LADO / max(original.shape[:2]))
        self.g = self._gris(original, self.e)
        self.sift = cv2.SIFT_create(6000, contrastThreshold=.02)
        self.k, self.d = self.sift.detectAndCompute(self.g, cv2.erode(cv2.resize(original[..., 3], self.g.shape[::-1]), np.ones((3, 3))))
        em = 420 / max(original.shape[:2])
        self.mini = self._borde(self._gris(original, em)); self.mini6 = self._borde(self._gris(original, em * .6))
        self.mini_al = cv2.dilate(cv2.resize(original[..., 3], self.mini.shape[::-1], interpolation=cv2.INTER_AREA), np.ones((5, 5))) > 60
        # lados donde la imagen corta al personaje: por ahi una pieza completa puede salirse (izq, arriba, der, abajo)
        a = self.mini_al; self.corta = [b.mean() > .12 for b in (a[:, 2], a[2], a[:, -3], a[-3])]
        H, W = a.shape; x, y = np.arange(W * 2) - W * .75, np.arange(H * 2) - H * .75; c = self.corta     # a media escala, con margen alrededor
        self.libre = (c[0] & (x < 0))[None] | (c[2] & (x >= W / 2))[None] | (c[1] & (y < 0))[:, None] | (c[3] & (y >= H / 2))[:, None]

    @staticmethod
    def _gris(rgba, e):
        g = cv2.cvtColor(_sobre_blanco(rgba), cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC)
        return cv2.GaussianBlur(g, (0, 0), 1.1)

    @staticmethod
    def _borde(g):
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.)
        return cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 1.2)

    def _puntos(self, p):
        """Parejas de detalles iguales entre la pieza y el original."""
        A, B = [], []
        for ep in {min(1., 1100 / max(p.shape[:2])), min(1.6, 700 / max(p.shape[:2]))}:
            k, d = self.sift.detectAndCompute(self._gris(p, ep), None)
            if d is None or len(k) < 8 or self.d is None or len(self.d) < 2: continue
            for a, b in cv2.BFMatcher().knnMatch(d, self.d, k=2):
                if a.distance < .85 * b.distance:
                    A.append(np.float32(k[a.queryIdx].pt) / ep); B.append(np.float32(self.k[a.trainIdx].pt) / self.e)
        return np.float32(A), np.float32(B)

    def nota(self, p, M):
        """Que tanto coinciden las lineas de la pieza colocada con las del original (0..1)."""
        em = self.mini.shape[1] / self.o.shape[1]; H, W = self.mini.shape
        q = poner(p, np.float32(M) * em, (W, H)); m = q[..., 3] > 128
        # lo que sale por un lado cortado no cuenta en contra, mientras quede bastante a la vista para comparar
        N = np.float64(M); total = max(1, (p[..., 3] > 128).sum() * abs(np.linalg.det(N[:, :2])) * em * em); vista = min(1., m.sum() / total); mal = 0
        if vista < .97:
            f = em * .5; T = N * f; T[:, 2] += (W * .75, H * .75)
            z = cv2.warpAffine(p[..., 3], np.float32(T), (W * 2, H * 2), flags=cv2.INTER_NEAREST) > 128; mal = total - 4 * z[self.libre].sum() - m.sum()
        dentro = (m & self.mini_al).sum() / max(1, m.sum() + max(0, mal))
        if m.sum() < 60 or dentro < .5 or vista < .2: return 0.
        dentro *= .75 + .25 * vista
        m = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0
        if m.sum() < 40: return 0.
        t = self._borde(cv2.cvtColor(_sobre_blanco(q), cv2.COLOR_RGB2GRAY))[m]; o = self.mini[m]
        # por mosaicos: lo tapado por otra pieza no debe hundir la nota
        yy, xx = np.nonzero(m); blo = (yy // 28) * 100 + xx // 28; _, ib = np.unique(blo, return_inverse=True); n = np.bincount(ib)
        med = lambda v: np.bincount(ib, v) / n
        mt, mo = med(t), med(o); cov = med(t * o) - mt * mo; den = np.sqrt(np.maximum(med(t * t) - mt ** 2, 1) * np.maximum(med(o * o) - mo ** 2, 1))
        c = np.where(n > 80, cov / den, np.nan); w = n * np.sqrt(np.maximum(med(t * t) - mt ** 2, 0)); ok = np.isfinite(c)
        if not ok.any(): return 0.
        c, w = c[ok], w[ok] + 1e-3; i = np.argsort(-c); c, w = c[i], w[i]; mitad = np.cumsum(w) <= .65 * w.sum(); mitad[0] = True
        return float(max(0, (c[mitad] * w[mitad]).sum() / w[mitad].sum()) * dentro ** .5)

    def _forma(self, p, escalas, giros):
        """Respaldo: busca las lineas a varias escalas y giros. Devuelve las mejores."""
        em = self.mini.shape[1] / self.o.shape[1]; sal = []; h, w = p.shape[:2]
        for g in giros:
            for s in escalas:
                f = s * em * .6; R = cv2.getRotationMatrix2D((w / 2, h / 2), g, f); c = np.abs(R[:, :2])
                tw, th = int(h * c[0, 1] + w * c[0, 0]) + 2, int(h * c[0, 0] + w * c[0, 1]) + 2
                if min(tw, th) < 12: continue
                R[:, 2] += (tw / 2 - w / 2, th / 2 - h / 2); q = poner(p, R, (tw, th))
                t = self._borde(cv2.cvtColor(_sobre_blanco(q), cv2.COLOR_RGB2GRAY)); m = cv2.erode((q[..., 3] > 128).astype(np.float32), np.ones((3, 3)))
                img = cv2.copyMakeBorder(self.mini6, 30, 30, 30, 30, cv2.BORDER_CONSTANT)
                if th > img.shape[0] or tw > img.shape[1] or m.sum() < 60: continue
                r = cv2.matchTemplate(img, t * m, cv2.TM_CCOEFF_NORMED); _, v, _, (x, y) = cv2.minMaxLoc(r)
                M = R.copy(); M[:, 2] += (x - 30, y - 30); sal.append((v * (tw * th) ** .08, np.float32(M / (em * .6))))
        return [M for _, M in sorted(sal, key=lambda q: -q[0])[:6]]

    def _cortada(self, p, base):
        """Pieza que en gran parte queda fuera de la imagen: compara solo el pedazo que se alcanza a ver."""
        H, W = self.mini.shape; em = W / self.o.shape[1]; h, w = p.shape[:2]; sal = []
        for g in (0, -5, 5):
            f = base * em; R = cv2.getRotationMatrix2D((w / 2, h / 2), g, f); c = np.abs(R[:, :2])
            tw, th = int(h * c[0, 1] + w * c[0, 0]) + 2, int(h * c[0, 0] + w * c[0, 1]) + 2
            if min(tw, th) < 12: continue
            R[:, 2] += (tw / 2 - w / 2, th / 2 - h / 2); q = poner(p, R, (tw, th))
            m = cv2.erode((q[..., 3] > 128).astype(np.float32), np.ones((3, 3))); t = self._borde(cv2.cvtColor(_sobre_blanco(q), cv2.COLOR_RGB2GRAY)) / 100 * m
            o = self.mini / 100; al = self.mini_al.astype(np.float32); uno = np.ones_like(o)
            cor = lambda a, b: cv2.matchTemplate(cv2.copyMakeBorder(a, th, th, tw, tw, cv2.BORDER_CONSTANT), b, cv2.TM_CCORR)
            n = np.maximum(cor(uno, m), 1); T, O = cor(uno, t), cor(o, m); vt = cor(uno, t * t) - T * T / n; vo = cor(o * o, m) - O * O / n
            v = (cor(o, t) - T * O / n) / np.sqrt(np.maximum(vt, 1e-2 * n) * np.maximum(vo, 1e-2 * n))
            v[(n < .2 * m.sum()) | (cor(al, m) < .85 * n)] = -1
            for _ in range(5):
                _, k, _, (x, y) = cv2.minMaxLoc(v)
                if k < .15: break
                M = R.copy(); M[:, 2] += (x - tw, y - th); sal.append((k, np.float32(M / em))); cv2.circle(v, (x, y), 6, -1, -1)
        return [M for _, M in sorted(sal, key=lambda q: -q[0])[:6]]

    def afinar(self, p, M):
        """Ajuste fino de posicion, giro y tamano con las lineas."""
        em = self.mini.shape[1] / self.o.shape[1]; mejor, M = self.nota(p, M), np.float64(M); h, w = p.shape[:2]
        for paso in (1., .5, .25):
            for _ in range(6):
                x, y = M @ (w / 2, h / 2, 1); cand = []
                for dx, dy, s, g in ((4, 0, 1, 0), (-4, 0, 1, 0), (0, 4, 1, 0), (0, -4, 1, 0), (0, 0, 1.04, 0), (0, 0, 1 / 1.04, 0), (0, 0, 1, 3), (0, 0, 1, -3)):
                    k = s ** paso; r = np.radians(g * paso); C, S = k * np.cos(r), k * np.sin(r)
                    T = np.array([[C, -S, x - C * x + S * y + dx * paso / em], [S, C, y - S * x - C * y + dy * paso / em], [0, 0, 1]])
                    N = (T @ np.vstack([M, [0, 0, 1]]))[:2]; cand.append((self.nota(p, N), N))
                v, N = max(cand, key=lambda q: q[0])
                if v <= mejor + 1e-4: break
                mejor, M = v, N
        return np.float32(M), mejor

    def _chica(self, p, base, cerca):
        """Cejas, ojos, boca: muy chicas para la busqueda normal. Compara el dibujo directo, con mas resolucion."""
        h, w = p.shape[:2]; H, W = self.g.shape; e = self.e; img = cv2.copyMakeBorder(self.g, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        sil = cv2.copyMakeBorder(cv2.resize(self.o[..., 3], (W, H), interpolation=cv2.INTER_AREA), 40, 40, 40, 40, cv2.BORDER_CONSTANT)
        ox = oy = 40
        if cerca is not None:      # solo cerca de las piezas grandes de la misma hoja
            g = .12 * max(cerca[2] - cerca[0], cerca[3] - cerca[1]); a, b = max(0, int(cerca[0] - g)), max(0, int(cerca[1] - g))
            z = np.s_[b:int(cerca[3] + g) + 80, a:int(cerca[2] + g) + 80]; img, sil = img[z], sil[z]; ox, oy = 40 - a, 40 - b
        mejores = []
        def prueba(s, g, caja=None):
            R = cv2.getRotationMatrix2D((w / 2, h / 2), g, s * e); c = np.abs(R[:, :2]); b = 4
            tw, th = int(h * c[0, 1] + w * c[0, 0]) + 2 * b, int(h * c[0, 0] + w * c[0, 1]) + 2 * b
            if min(tw, th) < 14 or tw > img.shape[1] or th > img.shape[0]: return
            R[:, 2] += (tw / 2 - w / 2, th / 2 - h / 2); q = poner(p, R, (tw, th))
            t = cv2.GaussianBlur(cv2.cvtColor(_sobre_blanco(q), cv2.COLOR_RGB2GRAY), (0, 0), 1.1)
            m = cv2.dilate((q[..., 3] > 100).astype(np.uint8), np.ones((5, 5)))
            if m.sum() < 60 or t[m > 0].std() < 8: return
            x0, y0, zona, zs = 0, 0, img, sil
            if caja:
                x0, y0 = max(0, int(caja[0] - tw / 2 - 12)), max(0, int(caja[1] - th / 2 - 12))
                zona, zs = img[y0:y0 + th + 24, x0:x0 + tw + 24], sil[y0:y0 + th + 24, x0:x0 + tw + 24]
                if zona.shape[0] < th or zona.shape[1] < tw: return
            v = np.nan_to_num(cv2.matchTemplate(zona, t, cv2.TM_CCOEFF_NORMED, mask=m), nan=0, posinf=0, neginf=0); v[np.abs(v) > 1.01] = 0
            cy, cx = np.mgrid[0:v.shape[0], 0:v.shape[1]]; cy, cx = cy + th // 2, cx + tw // 2
            v[zs[cy, cx] < 100] = 0
            v -= .45 * max(0, abs(np.log(s / base)) - .08)      # Gemini casi siempre respeta la escala
            for _ in range(1 if caja else 3):
                _, k, _, (x, y) = cv2.minMaxLoc(v); M = R.copy(); M[:, 2] += (x + x0 - ox, y + y0 - oy)
                mejores.append((k, s, g, (x + x0 + tw / 2, y + y0 + th / 2), np.float32(M / e))); cv2.circle(v, (x, y), 8, -1, -1)
        for s in base * np.geomspace(.5, 1.28, 12):
            for g in (0, -8, 8): prueba(s, g)
        for _, s, g, c, _ in sorted(mejores, key=lambda q: -q[0])[:6]:
            for ds in (.94, .97, 1, 1.03, 1.06):
                for dg in (-4, -2, 0, 2, 4): prueba(s * ds, g + dg, c)
        return max(mejores, key=lambda q: q[0])[::4] if mejores else None

    def _tapada(self, p, M, otras, base):
        """Segunda vuelta para piezas casi tapadas: mismo tamano que las demas y cubriendo lo que nadie cubre."""
        H, W = self.mini.shape; em = W / self.o.shape[1]; silueta = cv2.resize(self.o[..., 3], (W, H), interpolation=cv2.INTER_AREA) > 128
        u = np.zeros((H, W), bool)
        for q, N in otras: u |= poner(q, N * em, (W, H))[..., 3] > 100
        falta = silueta & ~(cv2.dilate(u.astype(np.uint8), np.ones((5, 5))) > 0); falta = cv2.morphologyEx(falta.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))).astype(np.float32)
        if falta.sum() < 40: return None
        fuera = (~silueta).astype(np.float32); h, w = p.shape[:2]; f = base * em; tw, th = max(6, round(w * f)), max(6, round(h * f))
        a = (cv2.resize(p[..., 3], (tw, th), interpolation=cv2.INTER_AREA) > 128).astype(np.float32)
        # la pieza puede salirse de la imagen: alrededor no suma ni resta
        z = lambda m: cv2.matchTemplate(cv2.copyMakeBorder(m, th, th, tw, tw, cv2.BORDER_CONSTANT), a, cv2.TM_CCORR)
        n = z(falta) / falta.sum() - 1.5 * z(fuera) / falta.sum(); sal = []
        n = cv2.GaussianBlur(n, (0, 0), 1)
        for _ in range(8):
            _, v, _, (x, y) = cv2.minMaxLoc(n)
            if v < .25: break
            N = np.float32([[base, 0, (x - tw) / em], [0, base, (y - th) / em]]); sal.append((v + .6 * self.nota(p, N), N))
            cv2.circle(n, (x, y), 9, -9, -1)
        return max(sal, key=lambda q: q[0]) if sal else None

    def todas(self, ps):
        """[(matriz, confianza 0..1)] por pieza."""
        cand = []
        for p, _, _ in ps:
            A, B = self._puntos(p); c = []
            for u in (.006, .014, .026):
                if len(A) < 5: break
                cv2.setRNGSeed(3)
                M, ok = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=max(self.o.shape[:2]) * u, maxIters=8000, confidence=.999)
                if M is None: continue
                s, g = np.hypot(M[0, 0], M[1, 0]), np.degrees(np.arctan2(M[1, 0], M[0, 0]))
                if .1 < s < 14 and abs(g) < 50: c.append((self.nota(p, M), int(ok.sum()), M))
            cand.append(c)
        firmes = [np.hypot(m[2][0, 0], m[2][1, 0]) for c in cand for m in [max(c, key=lambda q: q[0], default=None)] if m and m[0] > .45 and m[1] >= 10]
        base = float(np.median(firmes)) if firmes else None; sal = []
        for (p, _, _), c in zip(ps, cand):
            if base: c = [q for q in c if .5 < np.hypot(q[2][0, 0], q[2][1, 0]) / base < 2]
            m = max(c, key=lambda q: q[0], default=(0, 0, None)); op = [m[2]] if m[2] is not None else []
            if m[0] < .5 or m[1] < 12:
                mx = min(self.o.shape[0] / p.shape[0], self.o.shape[1] / p.shape[1]) * 1.1
                esc = base * np.linspace(.75, 1.3, 9) if base else np.geomspace(mx * .12, mx, 24)
                op += self._forma(p, esc, (0, -6, 6, -12, 12))
                if base and any(self.corta): op += self._cortada(p, base)
            if not op:
                f = base or min(1., mx * .4); H, W = self.o.shape[:2]      # sin pista: al centro y de su tamano
                sal.append((np.float32([[f, 0, W / 2 - f * p.shape[1] / 2], [0, f, H / 2 - f * p.shape[0] / 2]]), 0.)); continue
            op = sorted(op, key=lambda M: -self.nota(p, M))[:3]
            M, v = max((self.afinar(p, M) for M in op), key=lambda q: q[1]); sal.append((M, float(np.clip((v - .3) / .4, 0, 1))))
        chica = [bool(base) and max(p.shape[:2]) * base < .11 * max(self.o.shape[:2]) for p, _, _ in ps]
        grandes = [i for i, (_, v) in enumerate(sal) if v >= .6 and not chica[i]]
        if any(chica):
            cerca = None
            if grandes:
                c = np.concatenate([np.float32([[0, 0, 1], [ps[i][0].shape[1], 0, 1], [0, ps[i][0].shape[0], 1], [ps[i][0].shape[1], ps[i][0].shape[0], 1]]) @ sal[i][0].T for i in grandes]) * self.e
                cerca = (*c.min(0), *c.max(0))
            for i, es in enumerate(chica):
                if not es: continue
                m = self._chica(ps[i][0], base, cerca)
                if m and m[0] > .35: sal[i] = (m[1], float(np.clip((m[0] - .5) / .35, 0, 1)))
                elif sal[i][1] < .4: sal[i] = (sal[i][0], 0.)
        bien = grandes
        if len(bien) >= 2:
            e = [np.hypot(sal[i][0][0, 0], sal[i][0][1, 0]) for i in bien]
            if np.std(e) / np.mean(e) < .05:      # hoja pareja: todas al mismo tamano
                for i, (M, v) in enumerate(sal):
                    if v >= .6 or chica[i]: continue
                    m = self._tapada(ps[i][0], M, [(ps[j][0], sal[j][0]) for j in bien], float(np.median(e)))
                    if m: sal[i] = (m[1], .5 if m[0] > .8 else .3)
        return sal


def nombrar(ps, res, pedidas, tam):
    """Que parte es cada pieza, por el lugar que ocupa en el cuerpo y el orden pedido. [k o 0]"""
    from scipy.optimize import linear_sum_assignment as reparte
    n, m = len(ps), len(pedidas); e = 260 / max(tam); W, H = round(tam[0] * 1.6 * e), round(tam[1] * 1.6 * e)
    if not n or not m: return [0] * n
    al, c = [], []
    for (p, _, _), (M, _) in zip(ps, res):
        N = np.float32(M) * e; N[:, 2] += (.3 * tam[0] * e, .3 * tam[1] * e); a = poner(p, N, (W, H))[..., 3] > 100
        al.append(cv2.dilate(a.astype(np.uint8), np.ones((5, 5))) > 0); c.append(np.argwhere(a).mean(0)[::-1] if a.any() else np.float64([W / 2, H / 2]))
    c = np.array(c); toca = np.array([[i != j and (al[i] & al[j]).sum() > 12 for j in range(n)] for i in range(n)]).mean(1) * n / max(1, n - 1)
    # que tan llena es la silueta: un craneo es macizo, un peinado es un arco
    def macizo(p):
        q = cv2.findContours((p[..., 3] > 100).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return (p[..., 3] > 100).sum() / max(1, cv2.contourArea(cv2.convexHull(np.concatenate(q)))) if q else 0
    llena = np.array([macizo(p) for p, _, _ in ps]); fe = np.array([.35 + .65 * v for _, v in res])
    nom = [str(q["nombre"]).lower() for q in pedidas]; es = lambda *t: np.array([any(x in q for x in t) for q in nom])
    pelo, cab, cue, pie, bra = es("cabelo", "cabello", "pelo", "mech", "franja", "flequ"), es("cabeça", "cabeza"), es("corpo", "cuerpo", "torso"), es("perna", "pierna"), es("braço", "brazo")
    i, j = np.mgrid[0:n, 0:m]; C = .16 * np.abs(i - j * (n / m if n < m else 1)); u = lambda f: f[:, None] * fe[:, None]
    C = C + pelo * u(.8 * llena) + cab * u(.8 * (1 - llena)) + cue * u(1 - toca)
    def final(C):
        a, b = reparte(C); return C[a, b].sum(), a, b
    mejor = final(C)
    if cab.sum() == 1 and cue.sum() == 1 and (pie.any() or bra.any()) and n > 2:
        mejor = (np.inf,); jc, jt = int(np.argmax(cab)), int(np.argmax(cue))
        for h in range(n):
            for t in range(n):
                if h == t: continue
                eje = c[t] - c[h]; L = np.hypot(*eje)
                if L < 2: continue
                z = np.clip((c - c[t]) @ eje / L ** 2, -1.5, 1.5)     # -1 = a la altura de la cabeza, + = mas alla del torso
                D = C + pie * u(.6 * np.clip(1 - z, 0, 2)) + bra * u(.5 * np.clip(z - .2, 0, 2)) + pelo * u(.6 * np.hypot(*(c - c[h]).T) / L)
                D[h] = 9; D[:, jc] = 9; D[h, jc] = C[h, jc]; D[t] = 9; D[:, jt] = 9; D[t, jt] = C[t, jt]
                q = final(D); mejor = min(mejor, q, key=lambda v: v[0])
        if len(mejor) == 1: mejor = final(C)
    sal = [0] * n
    for a, b in zip(*mejor[1:]): sal[a] = int(pedidas[b]["k"])
    return sal


def amoldar(q, pj_chico, dentro):
    """Campo de deformacion suave para que el dibujo de la pieza calce con el original."""
    m = (q[..., 3] > 128) & dentro
    a = cv2.cvtColor(np.uint8(pj_chico), cv2.COLOR_RGB2GRAY); b = cv2.cvtColor(_sobre_blanco(q), cv2.COLOR_RGB2GRAY)
    b = np.where(m, b, a).astype(np.uint8); a, b = cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(b, (0, 0), 1.5)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f = dis.calc(a, b, None)
    H, W = a.shape; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d0 = cv2.GaussianBlur(np.abs(a.astype(np.float32) - b), (0, 0), 4); d1 = cv2.GaussianBlur(np.abs(a - cv2.remap(b, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR).astype(np.float32)), (0, 0), 4)
    lim = .04 * max(H, W); w = (m & (d1 < 26) & (d1 <= d0 + 1) & (np.hypot(f[..., 0], f[..., 1]) < lim)).astype(np.float32)
    s = .022 * max(H, W); den = cv2.GaussianBlur(w, (0, 0), s)
    return cv2.GaussianBlur(f * w[..., None], (0, 0), s) / (den[..., None] + .02)


def deformar(q, f, esc=1., x0=0, y0=0):
    """Aplica el campo f (hecho en chico) a un recorte que empieza en x0,y0 a escala esc."""
    H, W = q.shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = f if esc == 1 and not (x0 or y0) and f.shape[:2] == (H, W) else cv2.remap(f, np.float32((xx + x0) * esc), np.float32((yy + y0) * esc), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / esc
    a = q[..., 3:].astype(np.float32) / 255; z = np.dstack([q[..., :3] * a, a * 255])
    z = cv2.remap(z, xx + g[..., 0], yy + g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return np.dstack([np.clip(z[..., :3] / np.maximum(z[..., 3:] / 255, 1e-3), 0, 255), z[..., 3]]).astype(np.uint8)


def poner(p, M, tam):
    """Pieza deformada al lienzo original (alfa premultiplicado para no ensuciar orillas)."""
    W, H = tam; a = p[..., 3:].astype(np.float32) / 255
    q = np.dstack([p[..., :3] * a, a * 255])
    s = np.hypot(M[0][0], M[1][0])
    if s < .6: q = cv2.GaussianBlur(q, (0, 0), .45 / s)
    q = cv2.warpAffine(q, np.float32(M), (W, H), flags=cv2.INTER_CUBIC if s > 1 else cv2.INTER_LINEAR)
    al = np.clip(q[..., 3:], 0, 255)
    return np.dstack([np.clip(q[..., :3] / np.maximum(al / 255, 1e-3), 0, 255), al]).astype(np.uint8)


def igualar_tono(src, ref, donde):
    """Lleva el claro/oscuro de la pieza al del original, comparando lo que se ve en ambos."""
    if donde.sum() < 200: return src
    out = src.astype(np.float32)
    for c in range(3):
        q = np.percentile(src[..., c][donde], (5, 25, 50, 75, 95)); r = np.percentile(ref[..., c][donde], (5, 25, 50, 75, 95))
        if min(q[-1] - q[0], r[-1] - r[0]) < 110: continue   # se ve muy poco para juzgar el tono
        k, b = np.polyfit(q, r, 1); k = np.clip(k, .7, 1.4); out[..., c] = out[..., c] * k + np.mean(r - q * k)
    return np.clip(out, 0, 255).astype(np.uint8)


class Reconstruccion:
    """Decide que pieza se ve en cada punto del original."""

    def __init__(self, pj, colocadas):
        # colocadas: [(parte, pieza RGBA, matriz en pixeles del original)]
        self.pj = pj; self.col = colocadas
        e = pj.e; tam = (pj.w, pj.h); E = np.float32([[e], [e]])
        ori = cv2.GaussianBlur(pj.chico, (0, 0), 1.2)
        self.al, self.err, self.partes, self.campo = [], [], [], {}
        for k in dict.fromkeys(c[0] for c in colocadas):
            a = np.zeros((pj.h, pj.w), np.float32); er = np.full((pj.h, pj.w), 255, np.float32)
            for n, (_, p, M) in [(n, c) for n, c in enumerate(colocadas) if c[0] == k]:
                q = poner(p, np.float32(M) * E, tam)
                self.campo[n] = amoldar(q, pj.chico, pj.dentro); q = deformar(q, self.campo[n]); m = (q[..., 3] > 128) & pj.dentro
                q3 = igualar_tono(q[..., :3], np.uint8(pj.chico), m)
                f = cv2.GaussianBlur(np.where(q[..., 3:] > 128, q3, 255).astype(np.float32), (0, 0), 1.2)
                # tolera que el dibujo este corrido 2 px
                d = np.min([np.abs(np.roll(f, (dy, dx), (0, 1)) - ori).mean(-1) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], 0)
                d = cv2.GaussianBlur(d, (0, 0), 3)
                er = np.where(m, np.minimum(er, d), er); a = np.maximum(a, m)
            self.partes.append(k); self.al.append(a > 0); self.err.append(er)

    def orden(self, base=()):
        """De abajo hacia arriba: en cada encime gana la pieza que se parece mas a lo que se ve."""
        n = len(self.partes); G = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                z = self.al[i] & self.al[j]
                if z.sum() < 25: continue
                v = float(np.clip(self.err[j][z] - self.err[i][z], -40, 40).sum())
                G[i, j], G[j, i] = v, -v
        base = list(base); lugar = lambda k: base.index(k) if k in base else 99
        quedan, sal = list(range(n)), []
        while quedan:   # sale primero (al fondo) la que menos gana
            i = min(quedan, key=lambda i: (sum(max(0, G[i, j]) for j in quedan), lugar(self.partes[i]))); quedan.remove(i); sal.append(i)
        return [self.partes[i] for i in sal]

    def semillas(self, orden):
        pj = self.pj; s = np.zeros((pj.h, pj.w), np.uint8); menor = np.min(self.err, 0)
        for k in orden:
            if k not in self.partes: continue
            i = self.partes.index(k); s[self.al[i] & (self.err[i] < menor + 14)] = k
        # solo el centro de cada zona; el borde exacto lo decide la linea del original
        out = np.zeros_like(s)
        for k in np.unique(s[s > 0]):
            m = (s == k).astype(np.uint8)
            for r in (9, 5, 3):
                q = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)), borderValue=0)
                if q.sum() > .25 * m.sum() or r == 3: break
            lb, st = cv2.connectedComponentsWithStats(q, connectivity=8)[1:3]
            ok = np.zeros(len(st), bool); ok[1:] = st[1:, 4] >= max(12, .01 * q.sum())
            out[ok[lb]] = k
        return out

    def limites(self, k=None):
        """Caja (x0,y0,x1,y1) que ocupan las piezas, en pixeles del original."""
        c = []
        for q, p, M in self.col:
            if k is not None and q != k: continue
            h, w = p.shape[:2]; c.append((np.float32(M) @ np.float32([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]])).T)
        c = np.concatenate(c); return (*np.floor(c.min(0)).astype(int), *np.ceil(c.max(0)).astype(int))

    def fuente(self, k, x0, y0, W, H, e=1.):
        """Dibujo de Gemini para la parte k en la caja que empieza en x0,y0 (original), a escala e."""
        sal = np.zeros((H, W, 4), np.uint8)
        for n, (_, p, M) in [(n, q) for n, q in enumerate(self.col) if q[0] == k]:
            N = np.float32(M) * np.float32([[e], [e]]); N[0, 2] -= x0 * e; N[1, 2] -= y0 * e
            q = deformar(poner(p, N, (W, H)), self.campo[n], self.pj.e / e, x0 * e, y0 * e); sal = np.where(q[..., 3:] > sal[..., 3:], q, sal)
        return sal

    def entera(self, k):
        """La parte k tal como viene en la hoja, solo puesta en su lugar. (RGBA, x, y)"""
        x0, y0, x1, y1 = self.limites(k); return self.cruda(k, x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4), x0 - 2, y0 - 2

    def cruda(self, k, x0, y0, W, H, e=1.):
        sal = np.zeros((H, W, 4), np.uint8)
        for _, p, M in [q for q in self.col if q[0] == k]:
            N = np.float32(M) * e; N[0, 2] -= x0 * e; N[1, 2] -= y0 * e
            q = poner(p, N, (W, H)); sal = np.where(q[..., 3:] > sal[..., 3:], q, sal)
        return sal

    def crecer(self, marco):
        """Cuanto hay que ampliar el lienzo (izq, arriba, der, abajo) para no cortar lo que completo la hoja.
        Solo crece por los lados donde la imagen original cortaba al personaje."""
        W, H = self.pj.W, self.pj.H; x0, y0, x1, y1 = marco; t = 4; e = self.pj.e
        self.toca = toca = (x0 >= -t, y0 >= -t, x1 <= W + t, y1 <= H + t)
        if not any(toca): return (0, 0, 0, 0)
        a, b, c, d = self.limites(); m = [max(0, int(v)) if q else 0 for v, q in zip((-a, -b, c - W, d - H), (1, 1, 1, 1))]
        m = [min(v, 3 * max(W, H)) for v in m]
        if max(m) < 6: return (0, 0, 0, 0)
        # medir lo realmente dibujado, no la caja
        w, h = round((W + m[0] + m[2]) * e), round((H + m[1] + m[3]) * e); z = np.zeros((h, w), bool)
        for k in self.partes: z |= self.fuente(k, -m[0], -m[1], w, h, e)[..., 3] > 60
        z &= cv2.resize(self.zona(m).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if not z.any(): return (0, 0, 0, 0)
        ys, xs = np.nonzero(z); g = int(.012 * max(W, H)) + 4
        r = (m[0] - xs.min() / e, m[1] - ys.min() / e, xs.max() / e - m[0] - W, ys.max() / e - m[1] - H)
        return tuple(int(v + g) if v > 6 else 0 for v in r)

    def zona(self, m):
        """Lo que queda mas alla de los lados donde la imagen original cortaba al personaje."""
        W, H = self.pj.W, self.pj.H; z = np.zeros((H + m[1] + m[3], W + m[0] + m[2]), bool); t = self.toca
        if t[0]: z[:, :m[0]] = True
        if t[1]: z[:m[1]] = True
        if t[2]: z[:, m[0] + W:] = True
        if t[3]: z[m[1] + H:] = True
        return z
