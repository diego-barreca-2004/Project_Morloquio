"""La funzione del sito su Vercel. Qui c'è solo l'archivio privato: il resto è in `morloquio/`."""

import json
import os
from pathlib import Path, PurePosixPath

from vercel.blob import BlobError, BlobNotFoundError
from vercel.blob import sync as blob

from morloquio.nuvola import Nuvola, SportelloDelSito

RESTANO = 100  # versioni vecchie tenute come copie di sicurezza


def _nome(numero: int) -> str:
    return f"quaderno/{numero:06}.sqlite3"


class Archivio:
    def numeri(self) -> list[int]:
        trovati = blob.query_blobs(prefix="quaderno/")
        return [int(PurePosixPath(b.pathname).stem) for b in trovati]

    def esiste(self, numero: int) -> bool:
        try:
            blob.head_blob(_nome(numero))
        except BlobNotFoundError:
            return False
        return True

    def leggi(self, numero: int) -> bytes:
        return blob.get_blob(_nome(numero), access="private").body

    def scrivi(self, numero: int, contenuto: bytes) -> bool:
        try:
            blob.put_blob(_nome(numero), contenuto, access="private")
        except BlobError:
            if self.esiste(numero):
                return False
            raise
        if numero > RESTANO:
            blob.delete_blob(_nome(numero - RESTANO))
        return True


class handler(SportelloDelSito):
    nuvola = Nuvola(Archivio())
    chiave = os.environ["CHIAVE_LEZIONI"]
    ordine = json.loads((Path(__file__).parent.parent / "ordine.json").read_text())
