"""Il tavolo delle lezioni: pagina locale in cui si insegna alla rete che cos'è un sentiero."""

import hashlib
import json
import os
import platform
import subprocess
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from morloquio import dati, gpx, tessere, zona
from morloquio.quaderno import Quaderno, Rifiuto, esigi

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
MASSIMO = 20_000_000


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
    return {
        "centro": [lat, lon],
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


class Sportello(BaseHTTPRequestHandler):
    """Risponde solo a questo computer: controlla Host e, per le scritture, anche Origin."""

    protocol_version = "HTTP/1.1"

    @property
    def quaderno(self) -> Quaderno:
        return self.server.quaderno

    def log_message(self, *_):
        pass

    def rispondi(self, corpo, mime="application/json; charset=utf-8", stato=200, **testate):
        if not isinstance(corpo, bytes):
            corpo = json.dumps(corpo, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(stato)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("Cache-Control", testate.pop("Cache_Control", "no-store"))
        for nome, valore in testate.items():
            self.send_header(nome.replace("_", "-"), valore)
        self.end_headers()
        self.wfile.write(corpo)

    def errore(self, messaggio: str, stato: int):
        self.close_connection = True
        self.rispondi({"errore": messaggio}, stato=stato, Connection="close")

    def da_questo_computer(self) -> bool:
        porta = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{porta}", f"localhost:{porta}")

    def prossimo(self) -> str | None:
        completi = self.quaderno.completi()
        return next((i for i in self.server.sorteggio if i not in completi), None)

    def stato(self) -> dict:
        return {
            "tratti": self.quaderno.tratti(),
            "completi": self.quaderno.completi(),
            "tracce": self.quaderno.tracce(),
            "prossimo": self.prossimo(),
        }

    def do_GET(self):
        if not self.da_questo_computer():
            return self.errore("Richiesta non ammessa.", 403)
        if self.path in FILE:
            nome, mime = FILE[self.path]
            return self.rispondi((PAGINE / nome).read_bytes(), mime, Cache_Control="no-cache")
        if self.path == "/zona":
            return self.rispondi(descrizione_zona())
        if self.path == "/stato":
            return self.rispondi(self.stato())
        if self.path == "/lezioni.geojson":
            return self.rispondi(
                self.quaderno.esporta(),
                "application/geo+json",
                Content_Disposition='attachment; filename="lezioni.geojson"',
            )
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

    def do_POST(self):
        if (
            not self.da_questo_computer()
            or self.headers.get("Origin") != f"http://{self.headers['Host']}"
            or self.headers.get_content_type() != "application/json"
        ):
            return self.errore("Richiesta non ammessa.", 403)
        lunghezza = self.headers.get("Content-Length", "")
        if not lunghezza.isdigit() or int(lunghezza) > MASSIMO:
            return self.errore("Il file è troppo grande: il massimo è 20 MB.", 413)
        azione = {
            "/tratto": self.quaderno.salva,
            "/tratto/ritira": lambda d: self.quaderno.ritira(str(d.get("id"))),
            "/riquadro": self.riquadro,
            "/traccia": self.traccia,
            "/traccia/togli": lambda d: self.quaderno.togli_traccia(d.get("id")),
        }.get(self.path)
        corpo = self.rfile.read(int(lunghezza))
        if not azione:
            return self.errore("Pagina inesistente.", 404)
        try:
            d = json.loads(corpo)
            esigi(isinstance(d, dict), "Scheda non valida.")
            azione(d)
        except Rifiuto as motivo:
            return self.errore(str(motivo), 400)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            return self.errore("Scheda non valida.", 400)
        return self.rispondi(self.stato())

    def riquadro(self, d: dict):
        modo = "sorteggiato" if d.get("id") == self.prossimo() else "scelto"
        self.quaderno.completa(d.get("id"), d.get("completo"), modo)

    def traccia(self, d: dict):
        nome, contenuto = d.get("nome"), d.get("contenuto")
        esigi(isinstance(nome, str) and isinstance(contenuto, str), "Scheda non valida.")
        esigi(d.get("mia") is True, "Si possono caricare solo tracce registrate da te.")
        try:
            self.quaderno.aggiungi_traccia(*gpx.leggi(contenuto.encode(), nome))
        except Rifiuto:
            raise
        except ValueError as errore:
            raise Rifiuto(str(errore)) from errore


class Tavolo(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, porta: int, quaderno: Quaderno, ordine: tuple[str, ...]):
        super().__init__(("127.0.0.1", porta), Sportello)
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
