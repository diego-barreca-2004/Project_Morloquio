"""Il tavolo delle lezioni: pagina locale in cui si insegna alla rete che cos'è un sentiero."""

import hashlib
import os
import platform
import subprocess
import threading
import webbrowser
from functools import lru_cache
from http.server import ThreadingHTTPServer
from pathlib import Path

from morloquio import dati, tessere, zona
from morloquio.quaderno import Quaderno
from morloquio.sportello import Sportello, stato

PAGINE = Path(__file__).resolve().parent.parent / "web"
FILE = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/lezioni.css": ("lezioni.css", "text/css; charset=utf-8"),
    "/lezioni.js": ("lezioni.js", "text/javascript; charset=utf-8"),
    "/leaflet/leaflet.css": ("leaflet/leaflet.css", "text/css; charset=utf-8"),
    "/leaflet/leaflet.js": ("leaflet/leaflet.js", "text/javascript; charset=utf-8"),
}
OBIETTIVO = {"scelto": 10, "sorteggiato": 10}
SEME = "morloquio-lezione-1"


@lru_cache
def sorteggio(mosaico: Path = dati.PRONTI / "dtm.tif") -> tuple[str, ...]:
    """Tutti i riquadri di lezione coperti dal LiDAR, in ordine casuale ma sempre uguale."""
    aperti = {r.id for r in zona.lezioni()} & dati.coperti(mosaico)
    return tuple(sorted(aperti, key=lambda i: hashlib.sha256(f"{SEME}/{i}".encode()).hexdigest()))


def _bordo(ovest: int, sud: int, lato: int) -> list[list[float]]:
    angoli = [(ovest, sud), (ovest, sud + lato), (ovest + lato, sud + lato), (ovest + lato, sud)]
    return [[round(lat, 7), round(lon, 7)] for lon, lat in zona.in_gradi(angoli)]


@lru_cache
def descrizione_zona() -> dict:
    ((lon, lat),) = zona.in_gradi([zona.BORGO])
    latitudini, longitudini = zip(
        *_bordo(*zona.ORIGINE, zona.BLOCCO * len(zona.COLONNE)), strict=True
    )
    return {
        "centro": [lat, lon],
        "limiti": [
            [min(latitudini), min(longitudini)],
            [max(latitudini), max(longitudini)],
        ],
        "viste": {"foto": "/foto/{z}/{x}/{y}", "rilievo": "/rilievo/{z}/{x}/{y}"},
        "esame": [
            {
                "id": b,
                "bordo": _bordo(
                    zona.angolo(b)[0] - zona.FASCIA,
                    zona.angolo(b)[1] - zona.FASCIA,
                    zona.BLOCCO + 2 * zona.FASCIA,
                ),
            }
            for b in sorted(zona.esame())
        ],
        "riquadri": [
            {"id": r.id, "bordo": _bordo(r.ovest, r.sud, zona.LATO)} for r in zona.lezioni()
        ],
        "obiettivo": OBIETTIVO,
    }


class SportelloLocale(Sportello):
    """Risponde solo a questo computer."""

    def rifiuto(self) -> tuple[str, int] | None:
        porta = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{porta}", f"localhost:{porta}"):
            return "Richiesta non ammessa.", 403
        return None

    def origine(self) -> str:
        return f"http://{self.headers['Host']}"

    @property
    def ordine(self) -> tuple[str, ...]:
        return self.server.sorteggio

    def leggi(self, domanda):
        with self.server.turno:
            return domanda(self.server.quaderno)

    def cambia(self, azione) -> dict:
        with self.server.turno:
            azione(self.server.quaderno)
            return stato(self.server.quaderno, self.ordine)

    def altro(self):
        if self.path in FILE:
            nome, mime = FILE[self.path]
            return self.rispondi((PAGINE / nome).read_bytes(), mime, Cache_Control="no-cache")
        if self.path == "/zona":
            return self.rispondi(descrizione_zona())
        pezzi = self.path.split("/")
        if len(pezzi) == 5 and pezzi[1] in ("foto", "rilievo"):
            return self.tessera(pezzi[1], pezzi[2:])
        return self.errore("Pagina inesistente.", 404)

    def tessera(self, vista: str, posto: list[str]):
        if not all(p.isascii() and p.isdigit() and len(p) < 8 for p in posto):
            return self.errore("Pagina inesistente.", 404)
        try:
            immagine = getattr(tessere, vista)(*map(int, posto))
        except tessere.FotoNonDisponibile:
            return self.errore("La foto non arriva dal geoportale AGEA.", 502)
        immagine = immagine or tessere.VUOTA
        return self.rispondi(immagine, tessere.tipo(immagine), Cache_Control="max-age=86400")


class Tavolo(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, porta: int, quaderno: Quaderno, ordine: tuple[str, ...]):
        super().__init__(("127.0.0.1", porta), SportelloLocale)
        # Il ripasso non deve iniziare fra il controllo del giro e la lettura dei tratti.
        self.turno = threading.Lock()
        self.quaderno, self.sorteggio = quaderno, ordine


def _apri_browser(indirizzo: str) -> None:
    if "microsoft" in platform.release().lower():
        subprocess.run(["explorer.exe", indirizzo], check=False, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(indirizzo)


def apri(porta: int = 8769, browser: bool = True, cartella: Path = dati.RADICE / "privato") -> int:
    if not (dati.PRONTI / "dtm.tif").exists():
        print("Mancano i mosaici LiDAR. Le istruzioni sono in docs/DATI.md.")
        return 1
    os.umask(0o077)
    quaderno = Quaderno(cartella / "quaderno.sqlite3")
    try:
        tavolo = Tavolo(porta, quaderno, sorteggio())
    except OSError:
        print(
            f"La porta {porta} è occupata. Forse le lezioni sono già aperte: http://127.0.0.1:{porta}"
        )
        return 1
    indirizzo = f"http://127.0.0.1:{porta}"
    print(f"Lezioni aperte: {indirizzo}\nPer chiudere premi Ctrl+C.", flush=True)
    quaderno.copia()
    if browser:
        _apri_browser(indirizzo)
    try:
        tavolo.serve_forever()
    except KeyboardInterrupt:
        print(f"\nChiuso. Copia di sicurezza: {quaderno.copia()}")
    finally:
        tavolo.server_close()
    return 0
