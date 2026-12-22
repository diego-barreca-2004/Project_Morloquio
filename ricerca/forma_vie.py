"""La cavità di un sentiero si vede davvero nel LiDAR?

Confronta il profilo del terreno lungo vie note con quello di linee identiche spostate di 20-30 m.
Le vie note sono le lezioni scaricate dal tavolo:

    uv run --group ricerca python ricerca/forma_vie.py lezioni.geojson

La prima misura, fatta quando non c'era ancora nessuna lezione, ha usato OpenStreetMap solo per
sapere dove guardare. Niente di quella mappa è diventato un esempio per la rete. La zona d'esame
resta fuori in tutti i casi.
"""

import sys

import geopandas
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata

from morloquio import zona
from morloquio.dati import PRONTI, VUOTO

TRATTI = (6, 20, 50, 100)
SCOSTAMENTI = np.arange(-9, 9.01, 0.5)
PUNTI = 1_500
SOGLIA = 0.10


class Terreno:
    def __init__(self):
        with rasterio.open(PRONTI / "dtm.tif") as foglio:
            self.quote, self.inverso = foglio.read(1), ~foglio.transform
        self.quote[self.quote == VUOTO] = np.nan

    def profilo(self, punti, direzioni):
        """Quota media lungo la linea, a ogni distanza laterale. None se manca il LiDAR."""
        normali = np.c_[-direzioni[:, 1], direzioni[:, 0]]
        xy = punti[:, None] + SCOSTAMENTI[None, :, None] * normali[:, None]
        colonna, riga = self.inverso @ (xy[..., 0].ravel(), xy[..., 1].ravel())
        z = map_coordinates(self.quote, [riga - 0.5, colonna - 0.5], order=1, cval=np.nan)
        z = z.reshape(xy.shape[:2])
        return z.mean(0) if np.isfinite(z).all() else None


def segni(profilo):
    """Cavità netta, cavità rispetto al pendio (metri) e ripiano (da 0 a 1), centro entro 4 m."""

    def quota(da, a):
        return profilo[(SCOSTAMENTI >= da - 1e-6) & (SCOSTAMENTI <= a + 1e-6)].mean()

    netta = pendio = ripiano = -9.0
    for s in np.arange(-4, 4.01, 0.5):
        centro = quota(s - 0.5, s + 0.5)
        sinistra, destra = quota(s - 3.5, s - 2.5), quota(s + 2.5, s + 3.5)
        netta = max(netta, min(sinistra, destra) - centro)
        pendio = max(pendio, (sinistra + destra) / 2 - centro)
        fuori = abs(destra - sinistra) / 6
        if fuori >= 0.15:
            dentro = abs(quota(s + 1, s + 1) - quota(s - 1, s - 1)) / 2
            ripiano = max(ripiano, 1 - dentro / fuori)
    return netta, pendio, ripiano


def linea(geometria, centro, lunghezza):
    t = np.arange(centro - lunghezza / 2, centro + lunghezza / 2 + 0.01, 2.0)
    xy = np.array([geometria.interpolate(v).coords[0] for v in t])
    prima = np.array([geometria.interpolate(max(v - 1, 0)).coords[0] for v in t])
    dopo = np.array([geometria.interpolate(v + 1).coords[0] for v in t])
    d = dopo - prima
    return xy, d / np.maximum(np.hypot(*d.T)[:, None], 1e-6)


def aperto(x, y):
    return zona.riquadro_in(x, y) is not None and not zona.sigillato(x, y)


def misura(vie, terreno, caso):
    """Segni per ogni lunghezza, sugli stessi punti: vie vere, linee spostate, cella di 500 m."""
    geometrie = [g for g in vie.geometry if g.length > max(TRATTI) + 4]
    fine = np.cumsum([g.length for g in geometrie])
    vere, spostate, celle = [], [], []
    for posizione in caso.uniform(0, fine[-1], PUNTI):
        g = geometrie[int(np.searchsorted(fine, posizione))]
        centro = caso.uniform(max(TRATTI) / 2 + 1, g.length - max(TRATTI) / 2 - 1)
        x, y = g.interpolate(centro).coords[0]
        if not aperto(x, y):
            continue
        _, verso = linea(g, centro, 2)
        lato = caso.choice([-1, 1]) * caso.uniform(20, 30)
        sposta = lato * np.array([-verso[0, 1], verso[0, 0]])
        righe = []
        for scarto in (np.zeros(2), sposta):
            profili = [
                terreno.profilo(xy + scarto, d) for xy, d in (linea(g, centro, t) for t in TRATTI)
            ]
            righe.append(None if any(p is None for p in profili) else [segni(p) for p in profili])
        if None not in righe:
            vere.append(righe[0])
            spostate.append(righe[1])
            celle.append((x // 500, y // 500))
    return np.array(vere), np.array(spostate), np.unique(celle, axis=0, return_inverse=True)[1]


def riconosce(a, b):
    """Quante volte su 100 un valore di `a` supera uno di `b`. 50 vuol dire a caso."""
    ranghi = rankdata(np.r_[a, b])[: len(a)].sum()
    return 100 * (ranghi - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def intervallo(a, b, celle, caso, giri=200):
    """95%, ricampionando celle intere di 500 m: i punti vicini si somigliano."""
    gruppi = [np.flatnonzero(celle == c) for c in range(celle.max() + 1)]
    valori = []
    for _ in range(giri):
        scelti = np.concatenate([gruppi[i] for i in caso.integers(len(gruppi), size=len(gruppi))])
        valori.append(riconosce(a[scelti], b[scelti]))
    return np.percentile(valori, [2.5, 97.5])


def vie_note(file):
    if file.endswith(".gpkg"):
        strade = geopandas.read_file(file, layer="highways")
        return {
            "sentieri": strade[strade.highway == "path"],
            "piste": strade[strade.highway == "track"],
            "ruscelli": geopandas.read_file(file, layer="waterways"),
        }
    lezioni = geopandas.read_file(file)
    tipi = {"sentieri": "sentiero", "piste": "sterrata", "ruscelli": "fosso"}
    return {nome: lezioni[lezioni.tipo == tipo] for nome, tipo in tipi.items()}


def main(file):
    caso, terreno = np.random.default_rng(20261222), Terreno()
    misure = {
        nome: misura(d.to_crs(zona.CRS).explode(index_parts=False), terreno, caso)
        for nome, d in vie_note(file).items()
    }
    for nome, (vere, spostate, celle) in misure.items():
        print(f"\n{nome}: {len(vere)} punti in {celle.max() + 1} celle")
        for i, lunghezza in enumerate(TRATTI):
            cavita = [100 * (m[:, i, 1] >= SOGLIA).mean() for m in (vere, spostate)]
            righe = []
            for j, segno in enumerate(("netta", "sul pendio", "ripiano")):
                a, b = vere[:, i, j], spostate[:, i, j]
                da, al = intervallo(a, b, celle, caso)
                righe.append(f"{segno} {riconosce(a, b):.0f} ({da:.0f}-{al:.0f})")
            print(
                f"  su {lunghezza:3} m: cavità di 10 cm sul pendio {cavita[0]:.0f}% contro "
                f"{cavita[1]:.0f}% a caso; riconosce: {', '.join(righe)}"
            )
    acqua = misure["ruscelli"][0]
    for nome in ("sentieri", "piste"):
        quote = [riconosce(acqua[:, -1, j], misure[nome][0][:, -1, j]) for j in range(3)]
        print(f"{nome}: su 100 m un ruscello ha segni più forti {[round(q) for q in quote]} su 100")


if __name__ == "__main__":
    main(sys.argv[1])
