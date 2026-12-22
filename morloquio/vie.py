"""Dalle probabilità per pixel alle vie fra estremi e incroci."""

from collections import defaultdict

import numpy as np
from rasterio.transform import Affine
from scipy import ndimage
from skimage.measure import approximate_polygon
from skimage.morphology import closing, disk, skeletonize

from morloquio.esempi import CLASSI
from morloquio.pagella import Linea


def _tratti(asse):
    pixel = set(zip(*np.nonzero(asse), strict=True))
    vicini = {p: [] for p in sorted(pixel)}
    for (i, j), adiacenti in vicini.items():
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
            q = i + di, j + dj
            if q not in pixel:
                continue
            # La diagonale di un gomito non è un terzo ramo.
            if di and dj and ((i + di, j) in pixel or (i, j + dj) in pixel):
                continue
            adiacenti.append(q)
            vicini[q].append((i, j))

    usati = set()
    nodi = [p for p, v in vicini.items() if len(v) != 2]
    # Dopo i nodi restano solo gli anelli senza incroci.
    for p in [*nodi, *vicini]:
        for q in vicini[p]:
            if (p, q) in usati:
                continue
            tratto = [p]
            a, b = p, q
            while True:
                usati.update(((a, b), (b, a)))
                tratto.append(b)
                if b == p or len(vicini[b]) != 2:
                    break
                c, d = vicini[b]
                a, b = b, d if c == a else c
            yield np.array(tratto).T


def linee(
    probabilita: np.ndarray, griglia: Affine, soglia: float, minimo: float = 20.0
) -> list[Linea]:
    via = probabilita[1] + probabilita[2]
    forti = via >= soglia
    if not forti.any():
        return []
    otto = np.ones((3, 3), bool)
    unita = ndimage.binary_propagation(forti, otto, mask=via >= soglia / 2)
    passo = np.hypot(griglia.a, griglia.d)
    asse = skeletonize(closing(unita, disk(round(1.5 / passo))))
    componenti, _ = ndimage.label(asse, otto)
    lunghezze = defaultdict(float)
    tratti = []
    for righe, colonne in _tratti(asse):
        gruppo = componenti[righe[0], colonne[0]]
        punti = np.column_stack(griglia @ (colonne + 0.5, righe + 0.5))
        lunghezze[gruppo] += np.linalg.norm(np.diff(punti, axis=0), axis=1).sum()
        tipo = CLASSI[1 + probabilita[1:, righe, colonne].sum(axis=1).argmax()]
        tratti.append((gruppo, tipo, punti))
    return [
        (tipo, approximate_polygon(punti, tolerance=0.5))
        for gruppo, tipo, punti in tratti
        if lunghezze[gruppo] >= minimo
    ]
