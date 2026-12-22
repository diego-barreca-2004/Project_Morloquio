"""Le risposte alla pagina delle lezioni, uguali sul computer e sul sito.

Chi eredita dice chi può entrare (`rifiuto`, `origine`), dove sta il quaderno (`leggi`, `cambia`),
in che ordine escono i riquadri a caso (`ordine`) e quali altre pagine esistono (`altro`).
"""

import json
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler

from morloquio import gpx
from morloquio.quaderno import Quaderno, Rifiuto, esigi

IMMAGINI = "'self' data:"


def sicurezza(immagini: str = IMMAGINI) -> str:
    return (
        f"default-src 'self'; img-src {immagini}; base-uri 'none'; form-action 'self'; "
        "frame-ancestors 'none'"
    )


def prossimo(quaderno: Quaderno, ordine: Sequence[str]) -> str | None:
    completi = quaderno.completi()
    return next((i for i in ordine if i not in completi), None)


def stato(quaderno: Quaderno, ordine: Sequence[str]) -> dict:
    ripasso = quaderno.ripasso_in_corso()
    return {
        "ripasso": ripasso,
        "da_ripassare": quaderno.da_ripassare(),
        "tratti": quaderno.tratti_ripasso(ripasso) if ripasso else quaderno.tratti(),
        "completi": quaderno.completi(),
        "tracce": [] if ripasso else quaderno.tracce(),
        "proposte": [] if ripasso else quaderno.proposte(),
        "prossimo": None if ripasso else prossimo(quaderno, ordine),
    }


def _riquadro(quaderno: Quaderno, ordine: Sequence[str], d: dict) -> None:
    identificativo, completo = d.get("id"), d.get("completo")
    if d.get("modo") == "ripasso":
        quaderno.completa(identificativo, completo, "ripasso")
        return
    if completo is (identificativo in list(quaderno.completi())):
        return  # Richiesta ripetuta: segnarla di nuovo cambierebbe il modo in «scelto».
    modo = "sorteggiato" if identificativo == prossimo(quaderno, ordine) else "scelto"
    quaderno.completa(identificativo, completo, modo)


def _conferma(quaderno: Quaderno, ordine: Sequence[str], d: dict) -> None:
    """Chi conferma ha guardato tutto il riquadro, quindi è anche finito."""
    quaderno.conferma(d.get("riquadro"), d.get("tipi"))
    _riquadro(quaderno, ordine, {"id": d["riquadro"], "completo": True})


def _traccia(quaderno: Quaderno, _ordine: Sequence[str], d: dict) -> None:
    nome, contenuto = d.get("nome"), d.get("contenuto")
    esigi(isinstance(nome, str) and isinstance(contenuto, str), "Scheda non valida.")
    esigi(d.get("mia") is True, "Si possono caricare solo tracce registrate da te.")
    try:
        quaderno.aggiungi_traccia(*gpx.leggi(contenuto.encode(), nome))
    except ValueError as errore:
        raise Rifiuto(str(errore)) from errore


# Ripetere un'azione non deve cambiare niente: con poco campo la risposta si perde e si ripreme.
AZIONI = {
    "/tratto": lambda q, _, d: q.salva(d),
    "/tratto/ritira": lambda q, _, d: q.ritira(str(d.get("id"))),
    "/riquadro": _riquadro,
    "/proposte": lambda q, _, d: q.proponi(d.get("riquadro"), d.get("linee")),
    "/proposte/conferma": _conferma,
    "/traccia": _traccia,
    "/traccia/togli": lambda q, _, d: q.togli_traccia(d.get("id")),
}


def _applica(q: Quaderno, ordine: Sequence[str], percorso: str, d: dict) -> None:
    ripasso = q.ripasso_in_corso()
    if percorso in ("/tratto", "/tratto/ritira"):
        esigi(
            d.get("riquadro") == ripasso and d.get("giro", 1) == (2 if ripasso else 1),
            "Il giro è cambiato. Ricarica la pagina.",
        )
    elif ripasso:
        esigi(
            percorso == "/riquadro" and d.get("modo") == "ripasso" and d.get("id") == ripasso,
            "Finisci prima il ripasso.",
        )
    AZIONI[percorso](q, ordine, d)


class Sportello(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    massimo = 20_000_000

    def log_message(self, *_):
        pass

    def rispondi(self, corpo, mime="application/json; charset=utf-8", stato=200, **testate):
        if not isinstance(corpo, bytes):
            corpo = json.dumps(corpo, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(stato)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", sicurezza())
        self.send_header("Cache-Control", testate.pop("Cache_Control", "no-store"))
        for nome, valore in testate.items():
            self.send_header(nome.replace("_", "-"), valore)
        self.end_headers()
        self.wfile.write(corpo)

    def errore(self, messaggio: str, stato: int):
        self.close_connection = True
        self.rispondi({"errore": messaggio}, stato=stato, Connection="close")

    def do_GET(self):
        if motivo := self.rifiuto():
            return self.errore(*motivo)
        if self.path == "/stato":
            return self.rispondi(self.leggi(lambda q: stato(q, self.ordine)))
        if self.path == "/lezioni.geojson":
            dati = self.leggi(lambda q: None if q.ripasso_in_corso() else q.esporta())
            if dati is None:
                return self.errore("Finisci il ripasso prima di scaricare le lezioni.", 409)
            return self.rispondi(
                dati,
                "application/geo+json",
                Content_Disposition='attachment; filename="lezioni.geojson"',
            )
        return self.altro()

    def do_POST(self):
        if motivo := self.rifiuto():
            return self.errore(*motivo)
        if (
            self.headers.get("Origin") != self.origine()
            or self.headers.get_content_type() != "application/json"
        ):
            return self.errore("Richiesta non ammessa.", 403)
        lunghezza = self.headers.get("Content-Length", "")
        if not lunghezza.isdigit() or int(lunghezza) > self.massimo:
            massimo = self.massimo // 1_000_000
            return self.errore(f"Il file è troppo grande: il massimo è {massimo} MB.", 413)
        corpo = self.rfile.read(int(lunghezza))
        if self.path not in AZIONI:
            return self.errore("Pagina inesistente.", 404)
        try:
            d = json.loads(corpo)
            esigi(isinstance(d, dict), "Scheda non valida.")
            dopo = self.cambia(lambda q: _applica(q, self.ordine, self.path, d))
        except Rifiuto as motivo:
            return self.errore(str(motivo), 400)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            return self.errore("Scheda non valida.", 400)
        return self.rispondi(dopo)
