"""Quita un fondo chroma liso (verde, azul, rosa...) y limpia el borde tenido."""
import numpy as np, cv2


def _croma(c):
    """Componente de color sin brillo, en un plano."""
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    y = .299 * r + .587 * g + .114 * b
    return np.stack([b - y, r - y], -1)


def color_de_fondo(rgb):
    """Color que domina en la orilla de la imagen, o None si no es un chroma."""
    H, W = rgb.shape[:2]; m = max(3, min(H, W) // 60)
    o = np.concatenate([rgb[:m].reshape(-1, 3), rgb[:, :m].reshape(-1, 3), rgb[:, -m:].reshape(-1, 3), rgb[-m:].reshape(-1, 3)]).astype(np.float32)
    viva = o[(o.max(1) - o.min(1)) > 70]
    if len(viva) < .35 * len(o): return None
    q = (viva // 24).astype(int); k = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    v, n = np.unique(k, return_counts=True); centro = np.median(viva[k == v[n.argmax()]], 0)
    cerca = np.abs(viva - centro).max(1) < 45
    if cerca.sum() < .3 * len(o): return None
    return np.median(viva[cerca], 0)


def quitar(rgb):
    """Devuelve RGBA sin fondo, o None si la orilla no tiene un color chroma."""
    K = color_de_fondo(rgb)
    if K is None: return None
    c = rgb.astype(np.float32); ck = _croma(K[None])[0]; n2 = float((ck ** 2).sum())
    cc = _croma(c)
    t = (cc * ck).sum(-1) / n2                                     # cuanto hay del color del fondo
    otro = np.abs(cc[..., 0] * ck[1] - cc[..., 1] * ck[0]) / n2    # cuanto hay de otro color
    fondo = np.clip((t - .9 * otro - .10) / .72, 0, 1)
    # el fondo puro: lejos de el no se toca nada, asi no se agujeran prendas parecidas
    r = max(3, round(max(rgb.shape[:2]) / 500)); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    puro = cv2.morphologyEx((fondo > .97).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(puro, connectivity=8)
    grande = np.zeros(n, np.uint8); grande[1:] = st[1:, cv2.CC_STAT_AREA] >= 12
    zona = cv2.dilate(grande[lb], ker) > 0
    # rendijas delgadas pegadas al fondo, donde el color nunca llega a ser puro
    lejos = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10 * r + 1, 10 * r + 1))
    rend = (cv2.dilate(grande[lb], lejos) > 0) & (fondo > .3)
    zona |= cv2.dilate(rend.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fondo = np.where(zona, fondo, 0)
    a = 1 - fondo; a[a < .04] = 0
    # despejar el color real del borde y quitarle el tinte que quede
    f = np.clip((c - (1 - a[..., None]) * K) / np.maximum(a[..., None], .15), 0, 255)
    cf = _croma(f); sobra = np.clip((cf * ck).sum(-1) / n2, 0, 1)
    peso = (cv2.dilate(zona.astype(np.uint8), ker) > 0)
    # motitas sueltas del color del fondo dentro del dibujo: se les quita el tinte, no se agujeran
    n, lb, st, _ = cv2.connectedComponentsWithStats((t - .9 * otro > .12).astype(np.uint8), connectivity=8)
    mota = np.zeros(n, np.uint8); mota[1:] = st[1:, cv2.CC_STAT_AREA] < max(30, rgb.shape[0] * rgb.shape[1] * .0001)
    peso |= cv2.dilate(mota[lb], np.ones((3, 3), np.uint8)) > 0
    lum = float(K @ np.array([.299, .587, .114], np.float32))
    f = np.where(peso[..., None], np.clip(f - sobra[..., None] * (K - lum), 0, 255), f)
    return np.dstack([f, a * 255]).round().astype(np.uint8), tuple(int(v) for v in K)
