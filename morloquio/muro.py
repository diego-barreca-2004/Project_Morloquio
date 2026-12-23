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
from http.client import IncompleteRead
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
    ammesso = any(
        f["uso"] == "rete"
        and parti.hostname in f["siti"]
        and ("file" not in f or indirizzo == f["file"])
        for f in fonti().values()
    )
    if parti.scheme != "https" or not ammesso:
        raise Vietato(f"{parti.hostname} non è una fonte da cui la rete può imparare.")


def scarica(indirizzo: str, attesa: float = 20) -> bytes:
    """Contenuto di un indirizzo, solo se è di una fonte con uso `rete`."""
    _ammetti(indirizzo)
    with urllib.request.urlopen(indirizzo, timeout=attesa) as risposta:
        _ammetti(risposta.url)
        return risposta.read()


def pesi_dino(scarica_se_mancano: bool = False) -> Path:
    fonte = fonti()["dinov2"]
    percorso = DATI / "dinov2" / Path(fonte["file"]).name
    if not percorso.is_file():
        if not scarica_se_mancano:
            raise FileNotFoundError("Pesi DINOv2 assenti. Esegui uv run morloquio scarica-dino.")
        try:
            contenuto = scarica(fonte["file"], attesa=90)
        except IncompleteRead as errore:
            raise OSError(
                "Download interrotto. Riprova con uv run morloquio scarica-dino."
            ) from errore
        if hashlib.sha256(contenuto).hexdigest() != fonte["sha256"]:
            raise ValueError("Il download di DINOv2 ha un'impronta diversa. Controlla la fonte.")
        percorso.parent.mkdir(parents=True, exist_ok=True)
        with percorso.open("xb") as file:
            file.write(contenuto)
    if _impronta(percorso) != fonte["sha256"]:
        raise ValueError(f"{percorso} ha un'impronta diversa. Spostalo e ripeti scarica-dino.")
    return percorso


def _al_sito(link: str, percorso: str, dati: dict | None = None) -> bytes:
    """Parla con il sito delle lezioni. Il link personale è `https://sito/#chiave=...`."""
    sito, _, chiave = link.strip().partition("/#chiave=")
    if urlsplit(sito).scheme != "https" or not chiave:
        raise Vietato("Il link personale del sito non è completo.")
    testate = {"Authorization": f"Bearer {chiave}"}
    corpo = None
    if dati is not None:
        corpo = json.dumps(dati).encode()
        testate |= {"Origin": sito, "Content-Type": "application/json"}
    richiesta = urllib.request.Request(sito + percorso, corpo, testate)
    with urllib.request.urlopen(richiesta, timeout=60) as risposta:
        return risposta.read()


def lezioni(link: str) -> bytes:
    """Il quaderno disegnato sul sito, compresso.

    Non è una fonte: sono i disegni di chi insegna, e chi li riceve li ricontrolla uno per uno.
    """
    return _al_sito(link, "/quaderno.gz")


def proponi(link: str, riquadro: str, linee: list[dict]) -> None:
    """Manda sul sito le linee che chi insegna deve controllare."""
    _al_sito(link, "/proposte", {"riquadro": riquadro, "linee": linee})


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
