"""Le due viste della mappa: rilievo LiDAR disegnato qui e ortofoto AGEA 2024 scaricata a pezzi.

Le tessere seguono la griglia web standard (EPSG:3857, 256 pixel).
"""

import io
import math
import os
import tempfile
import threading
import urllib.error
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import array_bounds, from_origin
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy.ndimage import gaussian_filter

from morloquio import muro, zona
from morloquio.dati import DATI, PRONTI, VUOTO

MERCATORE = math.pi * 6_378_137
PIXEL = 256
BORDO = 24
ZOOM_MINIMO, ZOOM_FOTO, ZOOM_RILIEVO = 11, 18, 17
FOTO = (
    "https://geoportale.agea.gov.it/image/rest/services/AgEA/Ortofoto_AgEA_2024/ImageServer/WMTS"
    "/tile/1.0.0/AgEA_Ortofoto_AgEA_2024/default/GoogleMapsCompatible/{z}/{y}/{x}"
)
_scaricamenti = threading.BoundedSemaphore(4)


def _png(immagine: Image.Image) -> bytes:
    uscita = io.BytesIO()
    immagine.save(uscita, "PNG", compress_level=3)
    return uscita.getvalue()


VUOTA = _png(Image.new("LA", (1, 1)))


class FotoNonDisponibile(Exception):
    """Il geoportale non ha risposto con un'immagine."""


@lru_cache
def _limiti() -> tuple[float, float, float, float]:
    ovest, sud = zona.ORIGINE
    est, nord = ovest + zona.BLOCCO * len(zona.COLONNE), sud + zona.BLOCCO * zona.RIGHE
    return transform_bounds(zona.CRS, 3857, ovest, sud, est, nord)


def nella_zona(z: int, x: int, y: int, zoom_massimo: int) -> bool:
    if not ZOOM_MINIMO <= z <= zoom_massimo:
        return False
    lato = 2 * MERCATORE / 2**z
    ovest, sud, est, nord = _limiti()
    return (
        ovest < -MERCATORE + (x + 1) * lato
        and est > -MERCATORE + x * lato
        and nord > MERCATORE - (y + 1) * lato
        and sud < MERCATORE - y * lato
    )


def della_zona(z: int) -> Iterator[tuple[int, int, int]]:
    """Tutte le tessere di un livello che toccano la zona."""
    ovest, sud, est, nord = _limiti()
    lato = 2 * MERCATORE / 2**z
    for x in range(int((ovest + MERCATORE) // lato), int((est + MERCATORE) // lato) + 1):
        for y in range(int((MERCATORE - nord) // lato), int((MERCATORE - sud) // lato) + 1):
            yield z, x, y


def ombreggia(quote: np.ndarray, passo: float) -> np.ndarray:
    """Grigio da 0 a 1: chiaro dove è piano, scuro dove è ripido.

    Un sentiero tagliato in un versante diventa una linea chiara su fondo scuro.
    """
    liscio = gaussian_filter(quote, 0.6 / passo)
    verso_sud, verso_est = np.gradient(liscio, passo)
    pendenza = np.hypot(verso_est, verso_sud)
    piano = 1 - np.clip(np.degrees(np.arctan(pendenza)) / 55, 0, 1)
    luce = np.zeros_like(liscio)
    alto = math.radians(40)
    for azimut in (315, 0, 270, 45):
        a = math.radians(azimut)
        verso_luce = -verso_est * math.sin(a) + verso_sud * math.cos(a)
        riflesso = verso_luce * math.cos(alto) + math.sin(alto)
        luce += np.clip(riflesso / np.sqrt(1 + pendenza**2), 0, 1) / 4
    locale = np.clip(0.5 + (liscio - gaussian_filter(liscio, 6 / passo)) / 1.6, 0, 1)
    return np.clip((0.45 * piano + 0.35 * luce + 0.20 * locale - 0.25) / 0.60, 0, 1)


@lru_cache(maxsize=1024)
def rilievo(z: int, x: int, y: int, mosaico: Path = PRONTI / "dtm.tif") -> bytes | None:
    """Tessera PNG del rilievo, trasparente dove manca il LiDAR. None se è tutta vuota."""
    if not nella_zona(z, x, y, ZOOM_RILIEVO):
        return None
    passo = 2 * MERCATORE / 2**z / PIXEL
    lato = PIXEL + 2 * BORDO
    griglia = from_origin(
        -MERCATORE + (x * PIXEL - BORDO) * passo,
        MERCATORE - (y * PIXEL - BORDO) * passo,
        passo,
        passo,
    )
    quadro = transform_bounds(3857, zona.CRS, *array_bounds(lato, lato, griglia))
    with rasterio.open(mosaico) as foglio:
        ideale = from_bounds(*quadro, foglio.transform)
        colonna, riga = max(0, math.floor(ideale.col_off)), max(0, math.floor(ideale.row_off))
        larghezza = min(foglio.width, math.ceil(ideale.col_off + ideale.width)) - colonna
        altezza = min(foglio.height, math.ceil(ideale.row_off + ideale.height)) - riga
        if larghezza <= 0 or altezza <= 0:
            return None
        finestra = Window(colonna, riga, larghezza, altezza)
        nord = MERCATORE - (y + 0.5) * PIXEL * passo
        reale = passo / math.cosh(nord / 6_378_137)
        riduzione = max(1, math.floor(reale))
        forma = (
            math.ceil(finestra.height / riduzione),
            math.ceil(finestra.width / riduzione),
        )
        sorgente = foglio.read(1, window=finestra, out_shape=forma)
        posizione = transform_from_bounds(*foglio.window_bounds(finestra), forma[1], forma[0])
    quote = np.full((lato, lato), np.nan, "float32")
    reproject(
        sorgente,
        quote,
        src_transform=posizione,
        src_crs=zona.CRS,
        src_nodata=VUOTO,
        dst_transform=griglia,
        dst_crs=3857,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    pieno = np.isfinite(quote)
    dentro = slice(BORDO, BORDO + PIXEL), slice(BORDO, BORDO + PIXEL)
    if not pieno[dentro].any():
        return None
    grigio = ombreggia(np.where(pieno, quote, quote[pieno].mean()).astype(float), reale)
    immagine = np.dstack([grigio * 255, pieno * 255]).astype("uint8")[dentro]
    return _png(Image.fromarray(immagine, "LA"))


def foto(z: int, x: int, y: int, deposito: Path = DATI / "cache" / "agea-2024") -> bytes | None:
    """Tessera dell'ortofoto AGEA 2024. Ogni tessera si scarica una volta sola."""
    if not nella_zona(z, x, y, ZOOM_FOTO):
        return None
    copia = deposito / str(z) / str(x) / str(y)
    if copia.exists():
        return copia.read_bytes()
    with _scaricamenti:
        try:
            contenuto = muro.scarica(FOTO.format(z=z, x=x, y=y))
        except (urllib.error.URLError, TimeoutError) as errore:
            raise FotoNonDisponibile(str(errore)) from errore
    if tipo(contenuto) == "application/octet-stream":
        raise FotoNonDisponibile("Il geoportale non ha mandato un'immagine.")
    copia.parent.mkdir(parents=True, exist_ok=True)
    descrittore, provvisoria = tempfile.mkstemp(dir=copia.parent)
    with os.fdopen(descrittore, "wb") as file:
        file.write(contenuto)
    os.replace(provvisoria, copia)
    return contenuto


def tipo(immagine: bytes) -> str:
    if immagine.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if immagine.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return "application/octet-stream"
