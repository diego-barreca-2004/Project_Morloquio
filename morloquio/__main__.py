"""Lezioni sul computer e sul sito, mosaici LiDAR e voto dei candidati su blocchi mai studiati."""

import argparse
import sys
from datetime import datetime
from pathlib import Path


def _studia(nomi: str) -> int:
    from morloquio import dati, esempi, studio, zona
    from morloquio.allievi.semplice import Semplice
    from morloquio.quaderno import Quaderno

    disponibili = {Semplice.nome: Semplice}
    richiesti = nomi.split(",")
    if any(nome not in disponibili for nome in richiesti):
        raise ValueError(f"Scegli fra i candidati disponibili: {', '.join(disponibili)}.")
    percorso = dati.RADICE / "privato" / "quaderno.sqlite3"
    if not percorso.is_file():
        raise ValueError("Apri morloquio lezioni e completa 10 riquadri in almeno 5 blocchi.")
    quaderno = Quaderno(percorso)
    modi = quaderno.completi()
    riquadri = [zona.riquadro(i) for i in modi]
    studio.controlla(riquadri)
    uscita = dati.RADICE / "runs" / datetime.now().strftime("%Y-%m-%d-%H%M")
    if uscita.exists():
        raise ValueError("Esiste già una pagella in questo minuto. Riprova fra un minuto.")
    tratti = quaderno.tratti()
    dtm, dsm = dati.PRONTI / "dtm.tif", dati.PRONTI / "dsm.tif"
    lezioni = [esempi.prepara(r, tratti, modi, dtm, dsm) for r in riquadri]
    origine = (sum(bool(t.get("proposta")) for t in tratti), len(tratti))
    studio.studia(
        {nome: disponibili[nome] for nome in richiesti}, lezioni, modi, uscita, origine=origine
    )
    print(f"Pagella in {uscita / 'pagella.md'} e {uscita / 'pagella.json'}.")
    return 0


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
    studia = comandi.add_parser("studia", help="valuta i candidati su blocchi mai studiati")
    studia.add_argument("--candidati", default="semplice", help="nomi separati da virgole")
    scelta = parser.parse_args(argomenti)

    if scelta.comando == "lezioni":
        from morloquio.lezioni import apri

        return apri(scelta.porta, not scelta.senza_browser)

    if scelta.comando in ("sito", "ritira", "proponi"):
        from morloquio import sito

        if scelta.comando == "proponi":
            return sito.proponi(scelta.file)
        return sito.ritira() if scelta.comando == "ritira" else sito.costruisci()

    if scelta.comando == "studia":
        try:
            return _studia(scelta.candidati)
        except (ValueError, OSError) as errore:
            print(errore, file=sys.stderr)
            return 1

    from morloquio.dati import PRONTI, prepara

    for nome, rotti in prepara(scelta.fogli).items():
        print(f"{PRONTI / nome}.tif pronto. Fogli illeggibili: {', '.join(rotti) or 'nessuno'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
