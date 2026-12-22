"""Lettura delle tracce GPS registrate da chi insegna."""

import math
from xml.etree import ElementTree

PASSO = 3  # metri fra un punto e il successivo: basta per una guida e il file resta leggero


def _alleggerisci(punti: list[list[float]]) -> list[list[float]]:
    tenuti = punti[:1]
    for p in punti[1:-1]:
        lon, lat = tenuti[-1]
        est = (p[0] - lon) * math.cos(math.radians(lat))
        if math.hypot(est, p[1] - lat) * 111_320 >= PASSO:
            tenuti.append(p)
    return [*tenuti, punti[-1]]


def leggi(contenuto: bytes, nome_file: str) -> tuple[str, str, list[list[list[float]]]]:
    """Nome, giorno di inizio (vuoto se manca) e linee in longitudine e latitudine."""
    if b"<!DOCTYPE" in contenuto or b"<!ENTITY" in contenuto:
        raise ValueError("Questo file GPX contiene parti non ammesse.")
    try:
        radice = ElementTree.fromstring(contenuto)
    except ElementTree.ParseError as errore:
        raise ValueError("Il file non è un GPX leggibile.") from errore
    linee = []
    for segmento in radice.iterfind(".//{*}trkseg"):
        try:
            punti = [
                [float(p.get("lon")), float(p.get("lat"))] for p in segmento.iterfind("{*}trkpt")
            ]
        except (TypeError, ValueError) as errore:
            raise ValueError("Il file GPX ha punti senza coordinate valide.") from errore
        if not all(math.isfinite(x) and abs(x) <= 180 and abs(y) < 85 for x, y in punti):
            raise ValueError("Il file GPX ha punti senza coordinate valide.")
        if len(punti) > 1:
            linee.append(_alleggerisci(punti))
    if not linee:
        raise ValueError("Nel file non c'è nessuna traccia.")
    nome = (radice.findtext(".//{*}trk/{*}name") or nome_file).strip()[:120]
    return nome, (radice.findtext(".//{*}trkpt/{*}time") or "")[:10], linee
