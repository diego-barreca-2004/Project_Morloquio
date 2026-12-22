"""Il sito delle lezioni: la stessa pagina del computer, per disegnare anche dal telefono.

Tutto ciò che non cambia, rilievo compreso, si prepara qui una volta. Online gira solo la funzione
di `sito/api/index.py`, che salva i disegni in un archivio privato.
"""

import gzip
import io
import itertools
import json
import shutil
import tempfile
import urllib.error
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from rasterio.errors import NotGeoreferencedWarning

from morloquio import lezioni, muro, tessere, zona
from morloquio.dati import DATI, PRONTI, RADICE
from morloquio.quaderno import Quaderno

MODELLO = RADICE / "sito"
USCITA = DATI / "sito"
MODULI = ("__init__", "zona", "quaderno", "gpx", "sportello", "nuvola")
ZOOM = range(12, tessere.ZOOM_RILIEVO + 1)  # la pagina non scende sotto 12
QUALITA = 90


def _webp(immagine: Image.Image, file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    immagine.convert("RGBA").save(file, "WEBP", quality=QUALITA, method=4)


def _rilievo(pubblico: Path, mosaico: Path) -> int:
    """Scrive le tessere con dentro qualcosa. Per le altre il sito risponde con `vuota.webp`."""

    def scrivi(posto: tuple[int, int, int]) -> bool:
        contenuto = tessere.rilievo(*posto, mosaico)
        if contenuto:
            z, x, y = map(str, posto)
            _webp(Image.open(io.BytesIO(contenuto)), pubblico / "rilievo" / z / x / f"{y}.webp")
        return bool(contenuto)

    _webp(Image.new("LA", (1, 1)), pubblico / "vuota.webp")
    with warnings.catch_warnings(), ThreadPoolExecutor(8) as mani:
        # rasterio lo nasconde da sé, ma con più mani insieme ogni tanto gli sfugge.
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return sum(mani.map(scrivi, itertools.chain.from_iterable(map(tessere.della_zona, ZOOM))))


def prepara(uscita: Path = USCITA, mosaico: Path = PRONTI / "dtm.tif") -> int:
    """Rifà la cartella da pubblicare e dice quante tessere contiene."""
    uscita.mkdir(parents=True, exist_ok=True)
    for cartella in ("api", "morloquio", "public"):
        shutil.rmtree(uscita / cartella, ignore_errors=True)
    shutil.copytree(MODELLO, uscita, dirs_exist_ok=True)
    (uscita / "morloquio").mkdir()
    for modulo in MODULI:
        shutil.copy(RADICE / "morloquio" / f"{modulo}.py", uscita / "morloquio")
    (uscita / "ordine.json").write_text(json.dumps(lezioni.sorteggio(mosaico)))
    pubblico = uscita / "public"
    shutil.copytree(lezioni.PAGINE, pubblico)
    viste = {"foto": tessere.FOTO, "rilievo": "/rilievo/{z}/{x}/{y}.webp"}
    descrizione = json.dumps(lezioni.descrizione_zona() | {"viste": viste})
    (pubblico / "zona.json").write_text(descrizione, "utf-8")
    return _rilievo(pubblico, mosaico)


def costruisci() -> int:
    print(f"Tessere pronte: {prepara()}.")
    print(f"Per pubblicare: npx vercel@latest deploy --prod --cwd {USCITA}")
    return 0


def _link(cartella: Path) -> str | None:
    file = cartella / "sito.txt"
    if file.exists():
        return file.read_text("utf-8")
    print(f"Manca {file}: deve contenere il link personale del sito.")
    return None


def proponi(file: Path, cartella: Path = RADICE / "privato") -> int:
    """Manda sul sito le linee di `{riquadro: [[tipo, [[x, y], ...]], ...]}`.

    Le coordinate sono metri dall'angolo a sud ovest del riquadro.
    """
    if not (link := _link(cartella)):
        return 1
    for nome, linee in json.loads(file.read_text("utf-8")).items():
        dove = zona.riquadro(nome)
        pronte = []
        for tipo, metri in linee:
            gradi = zona.in_gradi([(dove.ovest + x, dove.sud + y) for x, y in metri])
            punti = [[round(lon, 7), round(lat, 7)] for lon, lat in gradi]
            pronte.append({"tipo": tipo, "punti": punti})
        try:
            muro.proponi(link, nome, pronte)
        except urllib.error.HTTPError as rifiuto:
            print(f"{nome}: {json.loads(rifiuto.read())['errore']}")
            return 1
        except (urllib.error.URLError, TimeoutError) as errore:
            print(f"{nome}: il sito non risponde ({errore}). Ripeti il comando.")
            return 1
        print(f"{nome}: {len(pronte)} linee da controllare sul sito.")
    return 0


def ritira(cartella: Path = RADICE / "privato") -> int:
    if not (link := _link(cartella)):
        return 1
    quaderno = Quaderno(cartella / "quaderno.sqlite3")
    quaderno.copia()
    try:
        contenuto = gzip.decompress(muro.lezioni(link))
    except (urllib.error.URLError, TimeoutError) as errore:
        print(f"Il sito non risponde ({errore}). Il quaderno su questo computer non è cambiato.")
        return 1
    with tempfile.TemporaryDirectory() as deposito:
        altro = Path(deposito) / "sito.sqlite3"
        altro.write_bytes(contenuto)
        novita = quaderno.unisci(altro)
    print(
        f"Novità dal sito: {novita}. Ora nel quaderno ci sono {len(quaderno.tratti())} tratti "
        f"e {len(quaderno.completi())} riquadri finiti."
    )
    return 0
