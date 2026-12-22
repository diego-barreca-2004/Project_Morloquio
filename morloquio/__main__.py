"""Comandi per le lezioni, sul computer e sul sito, e per i mosaici LiDAR."""

import argparse
from pathlib import Path


def main(argomenti: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="morloquio", description=__doc__)
    comandi = parser.add_subparsers(dest="comando", required=True)
    lezioni = comandi.add_parser("lezioni", help="apre la pagina in cui si disegnano i sentieri")
    lezioni.add_argument("--porta", type=int, default=8769)
    lezioni.add_argument("--senza-browser", action="store_true")
    prepara = comandi.add_parser(
        "prepara", help="unisce i fogli LiDAR del ministero in due mosaici"
    )
    prepara.add_argument("fogli", type=Path, help="cartella con dtm_1x1 e dsm_first_1x1")
    comandi.add_parser("sito", help="prepara in data/sito la pagina da pubblicare online")
    comandi.add_parser("ritira", help="porta su questo computer le lezioni disegnate sul sito")
    proponi = comandi.add_parser(
        "proponi", help="manda sul sito linee già disegnate, da confermare una volta controllate"
    )
    proponi.add_argument("file", type=Path, help="JSON con riquadri, tipi e punti in metri")
    scelta = parser.parse_args(argomenti)

    if scelta.comando == "lezioni":
        from morloquio.lezioni import apri

        return apri(scelta.porta, not scelta.senza_browser)

    if scelta.comando in ("sito", "ritira", "proponi"):
        from morloquio import sito

        if scelta.comando == "proponi":
            return sito.proponi(scelta.file)
        return sito.ritira() if scelta.comando == "ritira" else sito.costruisci()

    from morloquio.dati import PRONTI, prepara

    for nome, rotti in prepara(scelta.fogli).items():
        print(f"{PRONTI / nome}.tif pronto. Fogli illeggibili: {', '.join(rotti) or 'nessuno'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
