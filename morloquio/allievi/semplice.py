"""Il candidato che usa solo le forme del terreno."""

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from morloquio.esempi import ANGOLI, CLASSI, PASSO, Esempio

MASSIMO = 200_000


def _caratteristiche(e: Esempio, pixel):
    y, x = np.unravel_index(pixel, e.peso.shape)
    centro = e.terreno[:, y, x]
    angoli = ANGOLI[e.direzione[y, x]] if e.direzione is not None else np.zeros(len(x))
    dy, dx = np.sin(angoli) / PASSO, np.cos(angoli) / PASSO
    totale = np.zeros_like(centro)
    conteggio = np.zeros(len(pixel), dtype="uint8")
    altezza, larghezza = e.peso.shape
    for m in range(-10, 11):
        i = (y + np.rint(dy * m).astype(int)).clip(0, altezza - 1)
        j = (x + np.rint(dx * m).astype(int)).clip(0, larghezza - 1)
        valido = e.valido[i, j] if e.valido is not None else True
        totale += e.terreno[:, i, j] * valido
        conteggio += valido
    return np.concatenate([centro, totale / conteggio]).T


class Semplice:
    nome = "semplice"

    def impara(self, esempi: Sequence[Esempio], seme: int) -> None:
        caso = np.random.default_rng(seme)
        gruppi = []
        for classe in range(len(CLASSI)):
            per_riquadro = [np.flatnonzero((e.peso > 0) & (e.bersaglio == classe)) for e in esempi]
            if any(len(p) for p in per_riquadro):
                gruppi.append((classe, per_riquadro))
        if not gruppi:
            raise ValueError("Nessun pixel utile. Controlla le lezioni e il LiDAR.")
        self.classi = [classe for classe, _ in gruppi]
        if len(gruppi) == 1:
            return

        quota = min(MASSIMO // len(gruppi), min(sum(map(len, g)) for _, g in gruppi))
        campioni = [[] for _ in esempi]
        for _, gruppo in gruppi:
            limiti = np.cumsum([len(p) for p in gruppo])
            scelti = np.sort(caso.choice(limiti[-1], quota, replace=False))
            for i, pixel in enumerate(gruppo):
                inizio = limiti[i] - len(pixel)
                indici = scelti[(scelti >= inizio) & (scelti < limiti[i])]
                campioni[i].append(pixel[indici - inizio])
        dati, bersagli, pesi = [], [], []
        for e, parti in zip(esempi, campioni, strict=True):
            pixel = np.concatenate(parti)
            dati.append(_caratteristiche(e, pixel))
            bersagli.append(e.bersaglio.flat[pixel])
            pesi.append(e.peso.flat[pixel])
        self.modello = HistGradientBoostingClassifier(random_state=seme, early_stopping=False)
        with threadpool_limits(limits=1):
            self.modello.fit(
                np.concatenate(dati), np.concatenate(bersagli), sample_weight=np.concatenate(pesi)
            )

    def guarda(self, esempio: Esempio) -> np.ndarray:
        forma = esempio.peso.shape
        p = np.zeros((len(CLASSI), esempio.peso.size), dtype="float32")
        p[0] = 1
        pixel = (
            np.flatnonzero(esempio.valido) if esempio.valido is not None else np.arange(p.shape[1])
        )
        if len(self.classi) == 1:
            p[:, pixel] = 0
            p[self.classi[0], pixel] = 1
        else:
            with threadpool_limits(limits=1):
                for inizio in range(0, len(pixel), 65536):
                    parte = pixel[inizio : inizio + 65536]
                    dati = _caratteristiche(esempio, parte)
                    p[:, parte] = 0
                    p[np.ix_(self.classi, parte)] = self.modello.predict_proba(dati).T
        return p.reshape(len(CLASSI), *forma)
