"""Dove si lavora: la griglia dei riquadri e i blocchi sigillati per l'esame.

Un blocco è un quadrato di 2 km, un riquadro un quadrato di 250 m. I blocchi d'esame, più una
fascia di 250 m intorno, non si disegnano e non si usano per addestrare o scegliere la rete.
"""

import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache

from pyproj import Transformer

CRS = 32633
_metri = Transformer.from_crs(4326, CRS, always_xy=True)
ORIGINE = (554_000, 4_208_000)
COLONNE = "ABCDEF"
RIGHE = 6
BLOCCO = 2_000
LATO = 250
PER_LATO = BLOCCO // LATO

# Blocchi coperti dal LiDAR per almeno metà: quota coperta e altitudine media in metri.
BLOCCHI = {
    "B4": (0.67, 40),
    "B5": (0.78, 55),
    "C2": (0.83, 105),
    "C3": (1.00, 98),
    "C4": (1.00, 136),
    "C5": (1.00, 122),
    "C6": (0.67, 196),
    "D2": (0.76, 250),
    "D3": (1.00, 267),
    "D4": (1.00, 242),
    "D5": (1.00, 227),
    "D6": (0.68, 373),
    "E2": (0.98, 470),
    "E3": (1.00, 489),
    "E4": (1.00, 335),
    "E5": (1.00, 377),
    "E6": (0.69, 483),
    "F2": (0.78, 661),
    "F3": (0.90, 835),
    "F4": (0.89, 538),
    "F5": (0.88, 631),
    "F6": (0.61, 681),
}
SEME = "morloquio-esame-1"
# Chi insegna conosce meglio i dintorni del borgo: i blocchi entro 1 km restano alle lezioni.
BORGO = (559_439, 4_214_420)
RAGGIO_BORGO = 1_000
# La rete guarda anche intorno al punto che giudica: senza fascia vedrebbe il bordo dell'esame.
FASCIA = LATO


@dataclass(frozen=True)
class Riquadro:
    """Quadrato di 250 m con l'angolo sud-ovest in metri UTM 33N."""

    id: str
    ovest: int
    sud: int

    @property
    def blocco(self) -> str:
        return self.id.split("-")[0]

    @property
    def est(self) -> int:
        return self.ovest + LATO

    @property
    def nord(self) -> int:
        return self.sud + LATO


def angolo(blocco: str) -> tuple[int, int]:
    """Angolo sud-ovest di un blocco."""
    return (
        ORIGINE[0] + COLONNE.index(blocco[0]) * BLOCCO,
        ORIGINE[1] + (int(blocco[1]) - 1) * BLOCCO,
    )


def distanza_dal_borgo(blocco: str) -> float:
    ovest, sud = angolo(blocco)
    dx = max(ovest - BORGO[0], 0, BORGO[0] - ovest - BLOCCO)
    dy = max(sud - BORGO[1], 0, BORGO[1] - sud - BLOCCO)
    return math.hypot(dx, dy)


@cache
def esame() -> frozenset[str]:
    """Due blocchi sorteggiati in ogni fascia di quota, lontano dal borgo."""
    per_quota = sorted(BLOCCHI, key=lambda b: BLOCCHI[b][1])
    terzo = len(per_quota) // 3
    fasce = per_quota[:terzo], per_quota[terzo:-terzo], per_quota[-terzo:]
    scelti = set()
    for fascia in fasce:
        candidati = [b for b in fascia if distanza_dal_borgo(b) > RAGGIO_BORGO]
        candidati.sort(key=lambda b: hashlib.sha256(f"{SEME}/{b}".encode()).hexdigest())
        scelti.update(candidati[:2])
    return frozenset(scelti)


def sigillato(est: float, nord: float) -> bool:
    """Vero nei blocchi d'esame e nella fascia che li circonda."""
    return any(
        ovest - FASCIA <= est < ovest + BLOCCO + FASCIA
        and sud - FASCIA <= nord < sud + BLOCCO + FASCIA
        for ovest, sud in map(angolo, esame())
    )


def riquadro(identificativo: str) -> Riquadro:
    """Riquadro dal nome, per esempio `C4-37`. Il numero 1 è a nord-ovest, il 64 a sud-est."""
    trovato = re.fullmatch(r"([A-F][1-6])-([1-9]\d?)", identificativo)
    if not trovato or trovato[1] not in BLOCCHI or int(trovato[2]) > PER_LATO**2:
        raise ValueError(f"Riquadro sconosciuto: {identificativo!r}")
    riga, colonna = divmod(int(trovato[2]) - 1, PER_LATO)
    ovest, sud = angolo(trovato[1])
    return Riquadro(identificativo, ovest + colonna * LATO, sud + BLOCCO - (riga + 1) * LATO)


def riquadri(blocco: str) -> list[Riquadro]:
    return [riquadro(f"{blocco}-{n}") for n in range(1, PER_LATO**2 + 1)]


@cache
def lezioni() -> tuple[Riquadro, ...]:
    """I riquadri in cui si può insegnare."""
    return tuple(r for b in BLOCCHI for r in riquadri(b) if not sigillato(r.ovest, r.sud))


def riquadro_in(est: float, nord: float) -> Riquadro | None:
    """Riquadro che contiene il punto, o None fuori dalla zona di lavoro."""
    colonna, riga = int((est - ORIGINE[0]) // BLOCCO), int((nord - ORIGINE[1]) // BLOCCO)
    if not (0 <= colonna < len(COLONNE) and 0 <= riga < RIGHE):
        return None
    blocco = f"{COLONNE[colonna]}{riga + 1}"
    if blocco not in BLOCCHI:
        return None
    ovest, sud = angolo(blocco)
    x, y = int((est - ovest) // LATO), int((nord - sud) // LATO)
    return riquadro(f"{blocco}-{(PER_LATO - 1 - y) * PER_LATO + x + 1}")


def in_gradi(punti: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Da metri UTM a longitudine e latitudine."""
    lon, lat = _metri.transform(*zip(*punti, strict=True), direction="INVERSE")
    return list(zip(lon, lat, strict=True))


def in_metri(punti: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Da longitudine e latitudine a metri UTM."""
    est, nord = _metri.transform(*zip(*punti, strict=True))
    return list(zip(est, nord, strict=True))
