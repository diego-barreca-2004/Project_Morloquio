"""Il muro fra chi insegna e chi dà il voto.

Le mappe rivali non entrano mai nell'addestramento, nella scelta degli esempi o nella mappa: si
aprono alla fine, per il confronto. L'elenco dei dati ammessi è in `fonti.toml`. Questo è l'unico
modulo che scarica da internet e l'unico che dice dove sono i dati dei rivali.
"""

import hashlib
import json
import tomllib
import urllib.request
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from morloquio.dati import DATI, RADICE

USI = ("rete", "confronto", "occhio")
SIGILLO = RADICE / "esame" / "sigillo.json"


class Vietato(Exception):
    """Il muro non lascia passare: il messaggio dice perché."""


@cache
def fonti() -> dict[str, dict]:
    return tomllib.loads((RADICE / "fonti.toml").read_text("utf-8"))


def _ammetti(indirizzo: str) -> None:
    parti = urlsplit(indirizzo)
    siti = {s for f in fonti().values() if f["uso"] == "rete" for s in f["siti"]}
    if parti.scheme != "https" or parti.hostname not in siti:
        raise Vietato(f"{parti.hostname} non è una fonte da cui la rete può imparare.")


def scarica(indirizzo: str, attesa: float = 20) -> bytes:
    """Contenuto di un indirizzo, solo se è di una fonte con uso `rete`."""
    _ammetti(indirizzo)
    with urllib.request.urlopen(indirizzo, timeout=attesa) as risposta:
        _ammetti(risposta.url)
        return risposta.read()


def lezioni(link: str, attesa: float = 60) -> bytes:
    """Il quaderno disegnato sul sito, compresso. Il link personale è `https://sito/#chiave=...`.

    Non è una fonte: sono i disegni di chi insegna, e chi li riceve li ricontrolla uno per uno.
    """
    sito, _, chiave = link.strip().partition("/#chiave=")
    if urlsplit(sito).scheme != "https" or not chiave:
        raise Vietato("Il link personale del sito non è completo.")
    richiesta = urllib.request.Request(
        f"{sito}/quaderno.gz", headers={"Authorization": f"Bearer {chiave}"}
    )
    with urllib.request.urlopen(richiesta, timeout=attesa) as risposta:
        return risposta.read()


def _impronta(mappa: Path) -> str:
    with mappa.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def congela(mappa: Path, sigillo: Path = SIGILLO) -> dict:
    """Firma la mappa da portare all'esame. Si fa una volta sola, prima di aprire i rivali."""
    firma = {
        "mappa": mappa.name,
        "sha256": _impronta(mappa),
        "quando": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    sigillo.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sigillo.open("x", encoding="utf-8") as file:
            json.dump(firma, file, indent=2)
    except FileExistsError as errore:
        raise Vietato("C'è già una mappa congelata: un esame si fa una volta sola.") from errore
    return firma


def rivale(nome: str, mappa: Path, sigillo: Path = SIGILLO) -> Path:
    """Cartella dei dati di un rivale aperto. Si apre solo se la nostra mappa è ancora congelata."""
    if fonti().get(nome, {}).get("uso") != "confronto":
        raise Vietato(f"{nome} non è una mappa aperta da confrontare con un programma.")
    if not sigillo.exists():
        raise Vietato("Prima si congela la nostra mappa, poi si aprono quelle dei rivali.")
    if json.loads(sigillo.read_text("utf-8"))["sha256"] != _impronta(mappa):
        raise Vietato("La mappa è cambiata dopo il sigillo: il confronto non vale più.")
    return DATI / "confronto" / nome
