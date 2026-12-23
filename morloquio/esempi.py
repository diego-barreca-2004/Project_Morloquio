"""Dal quaderno e dai mosaici UTM a una lezione sulla griglia di mezzo metro."""

from collections.abc import Collection
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine, from_origin
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from morloquio import zona
from morloquio.dati import PASSO_FOTO
from morloquio.pagella import Linea
from morloquio.quaderno import INGANNI, controlla_posto

PASSO = PASSO_FOTO
CONTORNO = 64
LATO = zona.LATO + 2 * CONTORNO
CLASSI = ("niente", "naturale", "asfalto")
TERRENO = ("pendenza", "cavita", "ripiano", "locale", "vegetazione")
ANGOLI = np.arange(12) * np.pi / 12


@dataclass
class Esempio:
    riquadro: zona.Riquadro
    griglia: Affine
    terreno: np.ndarray
    foto: np.ndarray | None
    bersaglio: np.ndarray
    peso: np.ndarray
    disegni: tuple[Linea, ...] = ()
    direzione: np.ndarray | None = None
    valido: np.ndarray | None = None


def _leggi(percorso, r, passo=1, bande=1):
    """Spezza il contorno prima della lettura per non aprire pixel sigillati."""
    lato = int(LATO / passo)
    dati = np.full((bande, lato, lato), np.nan, "float32")
    tagli = (0, CONTORNO, LATO - CONTORNO, LATO)
    with rasterio.open(percorso) as foglio:
        t = foglio.transform
        if (
            foglio.crs != zona.CRS
            or t != from_origin(t.c, t.f, passo, passo)
            or t.c % passo
            or t.f % passo
        ):
            raise ValueError(f"{r.id}: controlla griglia e coordinate di {percorso.name}.")
        if bande == 4 and (foglio.count != 4 or foglio.dtypes != ("uint8",) * 4):
            raise ValueError(f"{r.id}: ricrea la foto con morloquio prepara-foto.")
        for a, b in pairwise(tagli):
            for c, d in pairwise(tagli):
                x, y = r.ovest - CONTORNO + c, r.nord + CONTORNO - a
                if zona.sigillato(x, y - 1):
                    continue
                finestra = foglio.window(x, y - (b - a), x + (d - c), y)
                pezzo = foglio.read(
                    list(range(1, bande + 1)),
                    window=finestra,
                    boundless=True,
                    masked=True,
                    out_dtype="float32",
                )
                dati[:, int(a / passo) : int(b / passo), int(c / passo) : int(d / passo)] = (
                    pezzo.filled(np.nan)
                )
    return dati


def scostamento(foto: np.ndarray, dsm: np.ndarray) -> float:
    """Traslazione in metri fra i bordi della foto e del DSM sulla griglia a mezzo metro."""
    grigio = foto.mean(axis=0) if foto.ndim == 3 else foto
    validi = np.isfinite(grigio) & np.isfinite(dsm)
    # Il bordo di un buco comune darebbe un falso accordo a zero metri.
    interni = ndimage.binary_erosion(validi, structure=np.ones((3, 3)))

    def bordi(immagine):
        z = immagine.astype("float32", copy=False)
        forza = np.hypot(ndimage.sobel(z, axis=0), ndimage.sobel(z, axis=1))
        campioni = forza[interni]
        if not campioni.size or np.ptp(campioni) == 0:
            raise ValueError("mancano bordi per allineare la foto al LiDAR.")
        forza -= campioni.mean()
        forza[~interni] = 0
        return forza

    spostamento, _, _ = phase_cross_correlation(bordi(dsm), bordi(grigio))
    return float(np.linalg.norm(spostamento)) * PASSO


def _foto(percorso, r, superficie, valido):
    try:
        dati = _leggi(percorso, r, PASSO, 4)
    except rasterio.errors.RasterioIOError as errore:
        raise ValueError(f"{r.id}: foto illeggibile. Controlla {percorso.name}.") from errore
    if not (dati[3, valido] > 0).all() or not np.isfinite(dati[:3, valido]).all():
        raise ValueError(f"{r.id}: manca la foto. Controlla la copertura dei fogli AGEA.")
    rgb = dati[:3] / 255
    rgb[:, ~valido] = 0
    dsm = superficie.repeat(2, 0).repeat(2, 1)
    dsm[~valido] = np.nan
    try:
        metri = scostamento(rgb, dsm)
    except ValueError as errore:
        raise ValueError(f"{r.id}: {errore}") from errore
    if metri > 2:
        raise ValueError(f"{r.id}: foto spostata di {metri:.2f} m. Controlla i GeoTIFF AGEA.")
    return rgb


def _nucleo(angolo):
    t = np.arange(-10, 11)
    nucleo = np.zeros((21, 21))
    y, x = np.rint(np.outer([np.sin(angolo), np.cos(angolo)], t)).astype(int)
    np.add.at(nucleo, (10 + y, 10 + x), 1 / 21)
    return nucleo


NUCLEI = tuple(map(_nucleo, ANGOLI))


def _rilievo(z, superficie, valido):
    # Il vicino valido evita di creare un precipizio artificiale al bordo di un buco.
    if not valido.all():
        indici = ndimage.distance_transform_edt(
            ~valido, return_distances=False, return_indices=True
        )
        z = z[tuple(indici)]
    pendenza = np.degrees(np.arctan(np.hypot(*np.gradient(z)))) / 45
    cavita = np.full_like(z, -np.inf)
    ripiano = np.zeros_like(z)
    direzione = np.zeros(z.shape, "uint8")
    for i, nucleo in enumerate(NUCLEI):
        centro = ndimage.convolve(z, nucleo)
        normale = np.array([np.cos(ANGOLI[i]), -np.sin(ANGOLI[i])])

        def striscia(metri, centro=centro, normale=normale):
            return ndimage.shift(centro, metri * normale, order=1, mode="nearest")

        a, b = striscia(-3), striscia(3)
        differenza = (a + b) / 2 - centro
        meglio = differenza > cavita
        direzione[meglio] = i
        cavita[meglio] = differenza[meglio]
        fuori = abs(a - b) / 6
        dentro = abs(striscia(1) - striscia(-1)) / 2
        rapporto = np.divide(dentro, fuori, out=np.ones_like(z), where=fuori > 1e-5)
        ripiano[meglio] = (1 - rapporto[meglio]).clip(0, 1)
    # Il riempimento di un buco largo potrebbe portare nella media quote oltre il contorno.
    media = ndimage.gaussian_filter(np.where(valido, z, 0), 10)
    massa = ndimage.gaussian_filter(valido.astype("float32"), 10)
    locale = z - np.divide(media, massa, out=media, where=massa > 0)
    canali = np.stack(
        [
            pendenza,
            cavita.clip(-0.5, 0.5) / 0.5,
            ripiano,
            locale.clip(-2, 2) / 2,
            (superficie - z).clip(0, 20) / 20,
        ]
    )
    canali[:, ~valido] = 0
    return canali.repeat(2, 1).repeat(2, 2), direzione.repeat(2, 0).repeat(2, 1)


def _entro(linee, tipi, raggio, x, y):
    """Distanza al segmento in metri, limitando i conti al rettangolo che lo contiene."""
    maschera = np.zeros((len(y), len(x)), bool)
    for tipo, punti in linee:
        if tipo not in tipi:
            continue
        for (x0, y0), (x1, y1) in pairwise(punti):
            dx, dy = x1 - x0, y1 - y0
            if dx == dy == 0:
                continue
            colonne = np.flatnonzero((x >= min(x0, x1) - raggio) & (x <= max(x0, x1) + raggio))
            righe = np.flatnonzero((y >= min(y0, y1) - raggio) & (y <= max(y0, y1) + raggio))
            if not colonne.size or not righe.size:
                continue
            u, v = x[colonne] - x0, y[righe, None] - y0
            t = ((u * dx + v * dy) / (dx * dx + dy * dy)).clip(0, 1)
            maschera[np.ix_(righe, colonne)] |= (u - t * dx) ** 2 + (v - t * dy) ** 2 <= raggio**2
    return maschera


def _etichette(griglia, disegni, completi, valido):
    centri = np.arange(valido.shape[0]) + 0.5
    x, y = griglia @ (centri, centri)
    bersaglio = np.zeros(valido.shape, "uint8")
    peso = np.zeros(valido.shape, "float32")
    for nome in completi:
        r = zona.riquadro(nome)
        peso[np.ix_((y >= r.sud) & (y < r.nord), (x >= r.ovest) & (x < r.est))] = 1
    peso[_entro(disegni, INGANNI, 3, x, y)] = 3
    for tipo, classe, larghezza, fascia in (
        ("sentiero", 1, 1.5, 4),
        ("sterrata", 1, 2, 4.5),
        ("asfalto", 2, 3, 6),
    ):
        peso[_entro(disegni, (tipo,), fascia, x, y)] = 0
        bersaglio[_entro(disegni, (tipo,), larghezza, x, y)] = classe
    peso[bersaglio > 0] = 1
    peso[~valido | _entro(disegni, ("incerto",), 5, x, y)] = 0
    return bersaglio, peso


def prepara(
    riquadro: zona.Riquadro,
    tratti: list[dict],
    completi: Collection[str],
    dtm: Path,
    dsm: Path,
    foto: Path | None = None,
) -> Esempio:
    r = riquadro
    controlla_posto(r.ovest, r.sud)
    griglia = from_origin(r.ovest - CONTORNO, r.nord + CONTORNO, PASSO, PASSO)
    z, superficie = _leggi(dtm, r)[0], _leggi(dsm, r)[0]
    valido = np.isfinite(z) & np.isfinite(superficie)
    if not valido[CONTORNO:-CONTORNO, CONTORNO:-CONTORNO].any():
        raise ValueError(f"{r.id}: manca il LiDAR. Controlla i mosaici.")
    validi = valido.repeat(2, 0).repeat(2, 1)
    rgb = None if foto is None else _foto(foto, r, superficie, validi)
    terreno, direzione = _rilievo(z, superficie, valido)
    disegni = []
    for tratto in tratti:
        punti = np.array(zona.in_metri(tratto["punti"]))
        if (punti.max(0) >= [r.ovest - CONTORNO - 6, r.sud - CONTORNO - 6]).all() and (
            punti.min(0) <= [r.est + CONTORNO + 6, r.nord + CONTORNO + 6]
        ).all():
            disegni.append((tratto["tipo"], punti))
    bersaglio, peso = _etichette(griglia, disegni, completi, validi)
    return Esempio(r, griglia, terreno, rgb, bersaglio, peso, tuple(disegni), direzione, validi)
