"""La tavola delle proposte non mostra mai la zona d'esame, nemmeno nel margine."""

import importlib.util
from pathlib import Path

from PIL import Image

from morloquio import zona

FILE = Path(__file__).parents[1] / "ricerca" / "tavola.py"


def test_il_margine_sigillato_resta_nero(monkeypatch):
    regole = importlib.util.spec_from_file_location("tavola", FILE)
    modulo = importlib.util.module_from_spec(regole)
    regole.loader.exec_module(modulo)
    lato = modulo.LATO_PX
    for occhio in ("foto", "rilievo"):
        monkeypatch.setattr(modulo, occhio, lambda *_: Image.new("RGB", (lato, lato), "white"))

    accanto = next(
        r
        for r in zona.lezioni()
        if all(zona.sigillato(r.ovest + x, r.sud + zona.LATO + 4) for x in (0, 125, 249))
    )
    foglio = modulo.tavola(accanto.id, [], (-8, -8), zona.LATO + 16)

    scala = lato / (zona.LATO + 16)
    for inizio in (0, lato + 10):
        colonna = inizio + int((117 + 8) * scala)
        assert foglio.getpixel((colonna, int(4 * scala))) == (0, 0, 0)
        assert foglio.getpixel((colonna, int(20 * scala))) == (255, 255, 255)
