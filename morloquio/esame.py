"""L'esame: chi ha più chilometri di vie davvero percorribili, e quanto ne siamo sicuri.

Tutte le mappe si uniscono in un solo elenco di tratti da circa 100 m. Un campione estratto a
sorte si controlla sul posto senza sapere chi lo mostra. Dove le mappe sono d'accordo la
differenza è zero comunque, quindi i controlli pesano di più dove sono in disaccordo.
Le regole complete sono in docs/PROTOCOLLO.md.
"""

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import variance

NOI = "morloquio"
PRECISIONE_MINIMA = 0.90
MINIMO_PER_STRATO = 15
Z = 1.96
ESITI = ("percorribile", "non_percorribile", "non_raggiunto")


@dataclass(frozen=True)
class Tratto:
    """`mappe` dice chi lo mostra. `esito` è None se il tratto non è stato estratto."""

    id: str
    metri: float
    mappe: frozenset[str]
    esito: str | None = None

    def __post_init__(self):
        if self.metri <= 0 or not self.mappe or self.esito not in (None, *ESITI):
            raise ValueError(f"Tratto non valido: {self}")


@dataclass(frozen=True)
class Stima:
    """Chilometri stimati con l'intervallo al 95%."""

    km: float
    minimo: float
    massimo: float


@dataclass(frozen=True)
class Esito:
    noi: Stima
    loro: Stima | None
    differenza: Stima
    precisione: float
    non_raggiunti: int
    verdetto: str


def strato(t: Tratto) -> str:
    """Chi mostra il tratto: solo noi, solo altri, oppure entrambi."""
    if NOI not in t.mappe:
        return "loro"
    return "noi" if len(t.mappe) == 1 else "comuni"


def estrai(tratti: Iterable[Tratto], quanti: int, seme: str = "morloquio-esame-1") -> list[str]:
    """Nomi dei tratti da controllare, mescolati e senza dire di chi sono."""

    def posto(nome: str) -> str:
        return hashlib.sha256(f"{seme}/{nome}".encode()).hexdigest()

    gruppi = defaultdict(list)
    for t in sorted(tratti, key=lambda t: posto(t.id)):
        gruppi[strato(t)].append(t)
    metri = {s: sum(t.metri for t in g) for s, g in gruppi.items()}
    quote = {s: min(MINIMO_PER_STRATO, len(g)) for s, g in gruppi.items()}
    while sum(quote.values()) < quanti:
        aperti = [s for s in quote if quote[s] < len(gruppi[s])]
        if not aperti:
            break
        quote[max(aperti, key=lambda s: metri[s] / quote[s])] += 1
    scelti = [t.id for s, g in gruppi.items() for t in g[: quote[s]]]
    return sorted(scelti, key=lambda nome: posto(f"ordine/{nome}"))


def _percorribile(t: Tratto) -> bool:
    """Un tratto non raggiunto conta contro di noi: falso se è nostro, vero se è di altri."""
    return NOI not in t.mappe if t.esito == "non_raggiunto" else t.esito == "percorribile"


def _totale(tratti: Sequence[Tratto], segno: Callable[[Tratto], int]) -> tuple[float, float]:
    """Metri percorribili pesati con `segno` (+1, 0, -1) e varianza della stima.

    Stimatore di rapporto stratificato. La varianza ha un minimo alla Agresti-Coull, così un
    campione tutto giusto non diventa una certezza.
    """
    gruppi = defaultdict(list)
    for t in tratti:
        gruppi[strato(t)].append(t)
    totale = incertezza = 0.0
    for gruppo in gruppi.values():
        if not any(segno(t) for t in gruppo):
            continue
        visti = [t for t in gruppo if t.esito]
        n = len(visti)
        if n < 2:
            raise ValueError("Servono almeno due controlli per ogni gruppo di tratti.")
        popolazione, campione = sum(t.metri for t in gruppo), sum(t.metri for t in visti)
        valori = [segno(t) * _percorribile(t) for t in visti]
        media = sum(t.metri * v for t, v in zip(visti, valori, strict=True)) / campione
        scarti = sum((t.metri * (v - media)) ** 2 for t, v in zip(visti, valori, strict=True))
        quota = (sum(map(abs, valori)) + 2) / (n + 4)
        varianza = max(n / (n - 1) * scarti / campione**2, quota * (1 - quota) / (n + 4))
        totale += popolazione * media
        incertezza += popolazione**2 * varianza * (1 - n / len(gruppo))
    return totale, incertezza


def _stima(metri: float, varianza: float) -> Stima:
    margine = Z * math.sqrt(varianza)
    return Stima(metri / 1000, (metri - margine) / 1000, (metri + margine) / 1000)


def _verdetto(differenza: Stima, precisione: float) -> str:
    if differenza.massimo < 0:
        return "perde"
    if differenza.minimo <= 0:
        return "non si sa ancora"
    if precisione < PRECISIONE_MINIMA:
        return "più chilometri, ma troppi sbagliati"
    return "vince"


def _nostri(tratti: Sequence[Tratto]) -> tuple[Stima, float]:
    metri, varianza = _totale(tratti, lambda t: NOI in t.mappe)
    return _stima(metri, varianza), metri / sum(t.metri for t in tratti if NOI in t.mappe)


def _persi(tratti: Sequence[Tratto]) -> int:
    return sum(t.esito == "non_raggiunto" for t in tratti)


def confronta(tratti: Sequence[Tratto], rivale: str) -> Esito:
    """Confronto con una mappa aperta, di cui si conosce la geometria."""
    noi, precisione = _nostri(tratti)
    loro = _stima(*_totale(tratti, lambda t: rivale in t.mappe))
    differenza = _stima(*_totale(tratti, lambda t: (NOI in t.mappe) - (rivale in t.mappe)))
    return Esito(
        noi, loro, differenza, precisione, _persi(tratti), _verdetto(differenza, precisione)
    )


def confronta_a_occhio(
    tratti: Sequence[Tratto],
    mostrati: Mapping[str, bool],
    metri_in_piu: Sequence[float],
    riquadri: int,
) -> Esito:
    """Confronto con una mappa chiusa, guardata da una persona e mai copiata.

    `mostrati` dice, per ogni nostro tratto controllato, se la mappa chiusa lo mostra.
    `metri_in_piu` sono i metri che la mappa chiusa mostra e noi no, uno per ogni riquadro
    guardato, fra i `riquadri` totali. Si danno tutti per percorribili: nel dubbio vince lei.
    """
    nostri = [t for t in tratti if NOI in t.mappe]
    if any(t.id not in mostrati for t in nostri if t.esito):
        raise ValueError("Per qualche tratto controllato manca la risposta sulla mappa chiusa.")
    if not 2 <= len(metri_in_piu) <= riquadri:
        raise ValueError("Servono almeno due riquadri guardati.")
    vantaggio, prima = _totale(nostri, lambda t: not mostrati.get(t.id, False))
    n = len(metri_in_piu)
    svantaggio = riquadri * sum(metri_in_piu) / n
    seconda = riquadri**2 * variance(metri_in_piu) / n * (1 - n / riquadri)
    noi, precisione = _nostri(tratti)
    differenza = _stima(vantaggio - svantaggio, prima + seconda)
    return Esito(
        noi, None, differenza, precisione, _persi(tratti), _verdetto(differenza, precisione)
    )
