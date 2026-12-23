"""Lezioni sul computer e sul sito, mosaici LiDAR e voto dei candidati su blocchi mai studiati."""

import argparse
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path

RETI = {f"unet-{occhi}": occhi for occhi in ("terreno", "foto", "entrambi")}
CANDIDATI = ("semplice", *RETI, "dino")


@contextmanager
def _riserva_gpu(cartella: Path):
    cartella.mkdir(parents=True, exist_ok=True)
    blocco = cartella / "gpu.lock"
    try:
        blocco.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError("Scheda grafica occupata. Attendi la fine dello studio.") from None
    try:
        processi = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if processi.returncode:
            raise ValueError("GPU non disponibile. Controlla l'accesso a CUDA.")
        if processi.stdout.strip():
            raise ValueError(
                "Scheda grafica occupata. Chiudi gli altri modelli prima dello studio."
            )
        try:
            import torch
        except ModuleNotFoundError:
            raise ValueError("Installa la rete con uv sync --all-groups.") from None
        if not torch.cuda.is_available():
            raise ValueError("CUDA non disponibile. Controlla il driver della scheda grafica.")
        yield
    finally:
        blocco.unlink()


def _studia(nomi: str, sessione: str | None, seme: int, quota: float) -> int:
    from morloquio import dati
    from morloquio.allievi.semplice import Semplice

    if sessione is not None and not sessione.replace("-", "").isalnum():
        raise ValueError("Per la sessione usa lettere, cifre e trattini.")
    richiesti = nomi.split(",")
    if any(nome not in CANDIDATI for nome in richiesti):
        raise ValueError(f"Scegli fra i candidati disponibili: {', '.join(CANDIDATI)}.")
    reti = RETI.keys() & richiesti
    con_dino = "dino" in richiesti
    with _riserva_gpu(dati.RADICE / "runs") if reti or con_dino else nullcontext():
        disponibili = {Semplice.nome: Semplice}
        if reti:
            from morloquio.allievi.unet import UNet

            disponibili.update({nome: partial(UNet, RETI[nome]) for nome in reti})
        if con_dino:
            from morloquio import muro
            from morloquio.allievi.dino import Dino

            muro.pesi_dino()
            disponibili["dino"] = Dino
        candidati = {nome: disponibili[nome] for nome in richiesti}
        return _valuta(candidati, sessione, seme, quota)


def _valuta(candidati: dict, sessione: str | None, seme: int, quota: float) -> int:
    from morloquio import dati, esempi, studio, zona
    from morloquio.quaderno import Quaderno

    percorso = dati.RADICE / "privato" / "quaderno.sqlite3"
    if not percorso.is_file():
        raise ValueError("Apri morloquio lezioni e completa 10 riquadri in almeno 5 blocchi.")
    quaderno = Quaderno(percorso)
    modi = quaderno.completi()
    riquadri = [zona.riquadro(i) for i in modi]
    studio.controlla(riquadri)
    uscita = dati.RADICE / "runs" / (sessione or datetime.now().strftime("%Y-%m-%d-%H%M"))
    if sessione and (uscita.is_symlink() or (uscita / "pagella.json").exists()):
        raise ValueError("Sessione non disponibile o già conclusa. Scegli un altro nome.")
    if not sessione and uscita.exists():
        raise ValueError("Esiste già una pagella in questo minuto. Riprova fra un minuto.")
    tratti = quaderno.tratti()
    dtm, dsm = dati.PRONTI / "dtm.tif", dati.PRONTI / "dsm.tif"
    con_foto = candidati.keys() & {"unet-foto", "unet-entrambi", "dino"}
    foto = dati.PRONTI / "foto.tif" if con_foto else None
    lezioni = [esempi.prepara(r, tratti, modi, dtm, dsm, foto) for r in riquadri]
    origine = (sum(bool(t.get("proposta")) for t in tratti), len(tratti))
    studio.studia(
        candidati,
        lezioni,
        modi,
        uscita,
        riprendi=sessione is not None,
        seme=seme,
        quota=quota,
        origine=origine,
        ripassi=quaderno.ripassi(),
        suggeriti=quaderno.ripassi_con_proposte(),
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
    foto = comandi.add_parser("prepara-foto", help="unisce le ortofoto originali AGEA 2024")
    foto.add_argument("fogli", type=Path, help="cartella con i GeoTIFF originali")
    comandi.add_parser("scarica-dino", help="scarica e controlla i pesi di DINOv2 ViT-S/14")
    comandi.add_parser("sito", help="prepara in data/sito la pagina da pubblicare online")
    comandi.add_parser("ritira", help="porta su questo computer le lezioni disegnate sul sito")
    proponi = comandi.add_parser(
        "proponi", help="manda sul sito linee già disegnate, da confermare una volta controllate"
    )
    proponi.add_argument("file", type=Path, help="JSON con riquadri, tipi e punti in metri")
    studia = comandi.add_parser("studia", help="valuta i candidati su blocchi mai studiati")
    studia.add_argument(
        "--candidati", default="semplice", help=f"nomi separati da virgole: {', '.join(CANDIDATI)}"
    )
    studia.add_argument("--seme", type=int, default=0, help="seme dello studio")
    studia.add_argument("--quota", type=float, default=1.0, help="frazione delle lezioni di studio")
    studia.add_argument(
        "--sessione", help="salva o riprende le divisioni in runs/NOME", metavar="NOME"
    )
    scelta = parser.parse_args(argomenti)

    if scelta.comando == "lezioni":
        from morloquio.lezioni import apri

        return apri(scelta.porta, not scelta.senza_browser)

    if scelta.comando in ("sito", "ritira", "proponi"):
        from morloquio import sito

        if scelta.comando == "proponi":
            return sito.proponi(scelta.file)
        return sito.ritira() if scelta.comando == "ritira" else sito.costruisci()

    if scelta.comando == "scarica-dino":
        from morloquio import muro

        try:
            print(f"{muro.pesi_dino(scarica_se_mancano=True)} pronto.")
        except (ValueError, OSError, muro.Vietato) as errore:
            print(errore, file=sys.stderr)
            return 1
        return 0

    if scelta.comando == "studia":
        try:
            return _studia(scelta.candidati, scelta.sessione, scelta.seme, scelta.quota)
        except (ValueError, OSError) as errore:
            print(errore, file=sys.stderr)
            return 1

    from morloquio.dati import PRONTI, prepara, prepara_foto

    if scelta.comando == "prepara-foto":
        try:
            print(f"{prepara_foto(scelta.fogli, PRONTI)} pronto.")
        except (ValueError, OSError) as errore:
            print(errore, file=sys.stderr)
            return 1
        return 0

    for nome, rotti in prepara(scelta.fogli).items():
        print(f"{PRONTI / nome}.tif pronto. Fogli illeggibili: {', '.join(rotti) or 'nessuno'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
