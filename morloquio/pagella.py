"""Metri di vie naturali riconosciuti e precisione delle proposte."""

from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass

import numpy as np
from scipy.spatial import cKDTree

from morloquio.zona import Riquadro

type Linea = tuple[str, np.ndarray]
NATURALI = ("sentiero", "sterrata", "naturale")


@dataclass(frozen=True)
class Voto:
    disegnati: int
    ritrovati: int
    trovati: int
    giusti: int

    @property
    def completezza(self) -> float:
        return self.ritrovati / self.disegnati if self.disegnati else 1.0

    @property
    def correttezza(self) -> float:
        return self.giusti / self.trovati if self.trovati else 1.0

    @property
    def f1(self) -> float:
        a, b = self.completezza, self.correttezza
        return 2 * a * b / (a + b) if a + b else 0.0


def campioni(punti: np.ndarray, r: Riquadro) -> np.ndarray:
    """Un punto al centro di ogni metro, senza ricominciare a ogni vertice."""
    lunghezze = np.linalg.norm(np.diff(punti, axis=0), axis=1)
    distanze = np.r_[0, lunghezze.cumsum()]
    metri = np.arange(0.5, distanze[-1], 1)
    x, y = (np.interp(metri, distanze, asse) for asse in punti.T)
    dentro = (x >= r.ovest) & (x < r.est) & (y >= r.sud) & (y < r.nord)
    return np.column_stack((x[dentro], y[dentro]))


def punti_di(linee: Sequence[Linea], tipi: Sequence[str], r: Riquadro) -> np.ndarray:
    parti = [campioni(p, r) for tipo, p in linee if tipo in tipi]
    return np.concatenate(parti) if parti else np.empty((0, 2))


def vicini(punti: np.ndarray, altri: np.ndarray, tolleranza: float) -> np.ndarray:
    return cKDTree(altri).query(punti)[0] <= tolleranza


def vota(
    vere: Sequence[Linea],
    trovate: Sequence[Linea],
    riquadro: Riquadro,
    tolleranza: float = 5.0,
) -> Voto:
    disegno = punti_di(vere, NATURALI, riquadro)
    proposte = punti_di(trovate, NATURALI, riquadro)
    escluse = punti_di(vere, ("asfalto", "incerto"), riquadro)
    valutabili = proposte[~vicini(proposte, escluse, tolleranza)]
    return Voto(
        len(disegno),
        int(np.count_nonzero(vicini(disegno, valutabili, tolleranza))),
        len(valutabili),
        int(np.count_nonzero(vicini(valutabili, disegno, tolleranza))),
    )


def somma(voti: Iterable[Voto]) -> Voto:
    totali = np.zeros(4, dtype=int)
    for voto in voti:
        totali += astuple(voto)
    return Voto(*totali.tolist())


def ricampiona(voti: Sequence[Voto], seme: int = 0, giri: int = 1000) -> list[Voto]:
    """A parità di seme e ordine, i candidati pescano gli stessi riquadri."""
    indici = np.random.default_rng(seme).integers(len(voti), size=(giri, len(voti)))
    metri = np.array([astuple(v) for v in voti]).reshape(-1, 4)
    return [Voto(*riga) for riga in metri[indici].sum(axis=1).tolist()]


def intervalli(voti: Sequence[Voto], seme: int = 0, giri: int = 1000) -> dict:
    """Intervalli al 95% ricampionando interi riquadri con reinserimento."""
    estratti = ricampiona(voti, seme, giri)
    return {
        nome: np.quantile([getattr(v, nome) for v in estratti], [0.025, 0.975]).tolist()
        for nome in ("completezza", "correttezza", "f1")
    }


def margine(voti: Sequence[Voto], seme: int = 0, giri: int = 1000) -> tuple[float, float]:
    basso, alto = intervalli(voti, seme, giri)["f1"]
    return basso, alto
