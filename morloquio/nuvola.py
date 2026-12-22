"""Il quaderno del sito: versioni numerate in un archivio privato, per chi ha il link personale.

Una versione scritta non cambia più. Se due telefoni salvano insieme, il secondo trova il numero
già preso, rilegge e ripete la sua azione: nessun disegno copre l'altro. Qui non c'è l'archivio
vero, che sta in `sito/api/index.py`, così questo codice si prova senza rete.
"""

import gzip
import hmac
import json
import tempfile
import time
import traceback
from collections.abc import Callable
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

from morloquio.quaderno import Quaderno, esigi
from morloquio.sportello import Sportello, stato

BISCOTTO = "__Host-morloquio"
DURATA = 400 * 24 * 3600  # il massimo che i browser concedono
TENTATIVI = 5
SCADENZA = 600  # secondi


class Nuvola:
    """`archivio` sa fare numeri, esiste, leggi e scrivi, che dà falso se il numero c'è già."""

    def __init__(self, archivio):
        self.archivio = archivio
        self._ultima = None  # tutto insieme, così due richieste non mescolano numero e contenuto

    def _ricorda(self, numero: int, contenuto: bytes) -> tuple[int, bytes]:
        self._ultima = time.time(), numero, contenuto
        return numero, contenuto

    def _ricordo(self) -> tuple[int, bytes] | None:
        """Scade, perché le versioni vecchie si buttano e da lì non si troverebbero le nuove."""
        if self._ultima and time.time() - self._ultima[0] < SCADENZA:
            return self._ultima[1:]
        return None

    def _rileggi(self) -> tuple[int, bytes]:
        numero, contenuto = self._ricordo() or (max(self.archivio.numeri(), default=0), None)
        while self.archivio.esiste(numero + 1):
            numero, contenuto = numero + 1, None
        if contenuto is None:
            contenuto = self.archivio.leggi(numero) if numero else b""
        return self._ricorda(numero, contenuto)

    @staticmethod
    def _usa[T](contenuto: bytes, azione: Callable[[Quaderno], T]) -> tuple[T, bytes]:
        with tempfile.TemporaryDirectory() as cartella:
            file = Path(cartella) / "quaderno.sqlite3"
            file.write_bytes(contenuto)
            return azione(Quaderno(file)), file.read_bytes()

    def leggi[T](self, domanda: Callable[[Quaderno], T]) -> T:
        return self._usa(self._rileggi()[1], domanda)[0]

    def cambia[T](self, azione: Callable[[Quaderno], T]) -> T:
        # Anche un'azione senza modifiche restituisce lo stato. Un altro telefono può
        # aver iniziato un ripasso e nascosto i disegni da quando li abbiamo letti.
        numero, contenuto = self._rileggi()
        for _ in range(TENTATIVI):
            esito, nuovo = self._usa(contenuto, azione)
            if nuovo == contenuto:
                return esito
            if self.archivio.scrivi(numero + 1, nuovo):
                self._ricorda(numero + 1, nuovo)
                return esito
            numero, contenuto = self._rileggi()
        raise ConnectionError("Troppi salvataggi insieme.")


class SportelloDelSito(Sportello):
    """Chi eredita aggiunge `nuvola`, `chiave` e `ordine`."""

    massimo = 4_000_000  # Vercel si ferma a 4,5 MB, sia in entrata sia in uscita

    def rifiuto(self) -> tuple[str, int] | None:
        try:
            biscotto = SimpleCookie(self.headers.get("Cookie", "")).get(BISCOTTO)
        except CookieError:
            biscotto = None
        chiavi = (
            biscotto.value if biscotto else "",
            self.headers.get("Authorization", "").removeprefix("Bearer "),
        )
        if any(hmac.compare_digest(c.encode(), self.chiave.encode()) for c in chiavi):
            return None
        return "Per disegnare apri il tuo link personale.", 401

    def origine(self) -> str:
        return f"https://{self.headers['Host']}"

    def leggi(self, domanda):
        return self.nuvola.leggi(domanda)

    def cambia(self, azione) -> dict:
        def e_racconta(quaderno: Quaderno) -> dict:
            azione(quaderno)
            dopo = stato(quaderno, self.ordine)
            esigi(
                len(json.dumps(dopo)) <= self.massimo,
                "Il quaderno è troppo grande per il sito. Togli una traccia GPS e riprova.",
            )
            return dopo

        return self.nuvola.cambia(e_racconta)

    def altro(self):
        if self.path == "/entra":
            biscotto = f"{BISCOTTO}={self.chiave}; Max-Age={DURATA}; Path=/; Secure; HttpOnly"
            return self.rispondi({}, Set_Cookie=f"{biscotto}; SameSite=Strict")
        if self.path == "/quaderno.gz":
            return self.rispondi(
                gzip.compress(self.leggi(lambda q: q.percorso.read_bytes())), "application/gzip"
            )
        return self.errore("Pagina inesistente.", 404)

    def _al_riparo(self, rispondi: Callable[[], None]) -> None:
        try:
            rispondi()
        except Exception:  # l'archivio è fuori da qui: qualunque guasto non deve perdere il disegno
            traceback.print_exc()
            self.errore(
                "L'archivio non risponde. Riprova fra un minuto: il disegno resta qui.", 503
            )

    def do_GET(self):
        self._al_riparo(super().do_GET)

    def do_POST(self):
        self._al_riparo(super().do_POST)
