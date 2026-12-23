"""Prove su blocchi mai studiati e pagella in metri."""

import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import datetime
from itertools import combinations
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from rasterio.transform import rowcol

from morloquio import zona
from morloquio.allievi import Allievo
from morloquio.esempi import CONTORNO, Esempio
from morloquio.pagella import (
    NATURALI,
    Voto,
    campioni,
    intervalli,
    punti_di,
    ricampiona,
    somma,
    vicini,
    vota,
)
from morloquio.quaderno import INGANNI, controlla_posto
from morloquio.vie import linee

SEME = 0
ORDINE = ("semplice", "unet-terreno", "unet-entrambi", "dino")
SOGLIE = (
    *(n / 10 for n in range(1, 10)),
    *(n / 100 for n in range(91, 100)),
    0.995,
    0.999,
    0.9995,
    0.9999,
)


def _lontani(a, b):
    return abs(a.ovest - b.ovest) > zona.LATO or abs(a.sud - b.sud) > zona.LATO


def pieghe(riquadri: Sequence[zona.Riquadro], quante: int = 5) -> list[tuple[list[str], list[str]]]:
    blocchi = sorted({r.blocco for r in riquadri})
    if quante < 2 or len(blocchi) < 2:
        raise ValueError("Servono almeno due blocchi per separare studio e prova.")
    divisioni = []
    for n in range(min(quante, len(blocchi))):
        esclusi = set(blocchi[n::quante])
        prova = [r for r in riquadri if r.blocco in esclusi]
        studio = [
            r.id for r in riquadri if r.blocco not in esclusi and all(_lontani(r, p) for p in prova)
        ]
        divisioni.append((studio, [r.id for r in prova]))
    return divisioni


def controlla(riquadri):
    for r in riquadri:
        controlla_posto(r.ovest, r.sud)
    if len({r.id for r in riquadri}) < 10 or len({r.blocco for r in riquadri}) < 5:
        raise ValueError("Completa almeno 10 riquadri in almeno 5 blocchi diversi.")


def _impronta(esempi, modi):
    impronta = hashlib.sha256()
    for e in esempi:
        nome = e.riquadro.id
        impronta.update(f"{nome}/{modi[nome]}".encode())
        for tipo, punti in e.disegni:
            impronta.update(tipo.encode())
            impronta.update(punti.tobytes())
        impronta.update(e.bersaglio.tobytes())
        impronta.update(e.peso.tobytes())
    return impronta.hexdigest()


def _isola(e, blocchi, omessi):
    """Esclude anche le misure di terreno che guardano oltre il bordo del blocco."""
    altezza, larghezza = e.peso.shape
    x, _ = e.griglia @ (np.arange(larghezza) + 0.5, 0)
    _, y = e.griglia @ (0, np.arange(altezza) + 0.5)
    esclusi = np.zeros_like(e.peso, dtype=bool)
    for blocco in blocchi:
        ovest, sud = zona.angolo(blocco)
        colonne = (x >= ovest - CONTORNO) & (x < ovest + zona.BLOCCO + CONTORNO)
        righe = (y >= sud - CONTORNO) & (y < sud + zona.BLOCCO + CONTORNO)
        esclusi[np.ix_(righe, colonne)] = True

    def oscura(dati):
        if dati is None:
            return None
        copia = dati.copy()
        copia[..., esclusi] = 0
        return copia

    if esclusi.any():
        e = replace(
            e,
            terreno=oscura(e.terreno),
            foto=oscura(e.foto),
            direzione=oscura(e.direzione),
            valido=~esclusi if e.valido is None else e.valido & ~esclusi,
        )
    # Un disegno omesso può pesare fino a 6 m oltre il bordo (fascia dell'asfalto).
    for r in omessi:
        colonne = (x >= r.ovest - 6) & (x < r.est + 6)
        righe = (y >= r.sud - 6) & (y < r.nord + 6)
        esclusi[np.ix_(righe, colonne)] = True
    if esclusi.any():
        e = replace(e, bersaglio=oscura(e.bersaglio), peso=oscura(e.peso))
    return e


def _lezioni(esempi, studio, prova):
    esclusi = {esempi[i].riquadro.blocco for i in prova}
    omessi = [esempi[i].riquadro for i in esempi.keys() - set(studio) - set(prova)]
    return {i: replace(_isola(esempi[i], esclusi, omessi), disegni=()) for i in studio}


def _riduci(studio, quota, seme):
    if quota == 1:
        return studio
    ordine = list(studio)
    np.random.default_rng(seme).shuffle(ordine)
    # Anche la quota minima deve permettere una verifica interna su un altro blocco.
    for a, b in combinations(ordine, 2):
        primo, altro = zona.riquadro(a), zona.riquadro(b)
        if primo.blocco != altro.blocco and _lontani(primo, altro):
            ordine = [a, b] + [i for i in ordine if i not in (a, b)]
            break
    limite = max(2, round(len(studio) * quota))
    return sorted(ordine[:limite])


def _soglia(crea, esempi, studio, seme=SEME):
    for interni, verifica in pieghe([esempi[i].riquadro for i in studio]):
        if interni and verifica:
            break
    else:
        raise ValueError("Completa altri riquadri lontani fra loro per scegliere la soglia.")
    allievo = crea()
    allievo.impara(list(_lezioni(studio, interni, verifica).values()), seme)
    voti = {s: [] for s in SOGLIE}
    for i in verifica:
        e = esempi[i]
        p = allievo.guarda(studio[i])
        for soglia, parziali in voti.items():
            parziali.append(vota(e.disegni, linee(p, e.griglia, soglia), e.riquadro))
    punteggi = {str(s): somma(v).f1 for s, v in voti.items()}
    migliore = max(SOGLIE, key=lambda s: punteggi[str(s)])
    return migliore, interni, verifica, punteggi


def _risultato(voti):
    if not voti:
        return {"riquadri": 0}
    totale = somma(voti)
    limiti = intervalli(voti, SEME)
    return {
        "riquadri": len(voti),
        "metri": asdict(totale),
        **{nome: getattr(totale, nome) for nome in limiti},
        "intervalli": limiti,
    }


def _accordo(ripassi, suggeriti):
    voti = {"con_proposte": [], "senza_proposte": []}
    for nome, (prima, dopo) in sorted(ripassi.items()):
        gruppo = "con_proposte" if nome in suggeriti else "senza_proposte"
        vere = [(tipo, np.asarray(punti)) for tipo, punti in prima]
        nuove = [(tipo, np.asarray(punti)) for tipo, punti in dopo]
        voti[gruppo].append(vota(vere, nuove, zona.riquadro(nome)))
    return {gruppo: _risultato(parziali) for gruppo, parziali in voti.items()}


def _errori(e, trovate, ambienti, inganni):
    r = e.riquadro
    esclusi = punti_di(e.disegni, ("asfalto", "incerto"), r)
    for errore, linee_da_contare, altre in (
        ("mancanti", e.disegni, trovate),
        ("falsi", trovate, e.disegni),
    ):
        riferimento = punti_di(altre, NATURALI, r)
        if errore == "mancanti":
            riferimento = riferimento[~vicini(riferimento, esclusi, 5)]
        for tipo, xy in linee_da_contare:
            if tipo not in NATURALI:
                continue
            punti = campioni(xy, r)
            if errore == "falsi":
                punti = punti[~vicini(punti, esclusi, 5)]
            if not len(punti):
                continue
            righe, colonne = rowcol(e.griglia, *punti.T)
            metri_alberi = e.terreno[4, righe, colonne].mean() * 20
            ambiente = "bosco" if metri_alberi > 2 else "aperto"
            sbagliati = punti[~vicini(punti, riferimento, 5)]
            ambienti[ambiente][errore] += len(sbagliati)
            if errore == "falsi":
                for nome in inganni:
                    inganno = punti_di(e.disegni, (nome,), r)
                    inganni[nome] += int(np.count_nonzero(vicini(sbagliati, inganno, 5)))


def _mosaici(ordinati):
    # L'impronta pubblica identifica le lezioni, ma i mosaici possono essere cambiati.
    h = hashlib.sha256()
    for e in ordinati:
        h.update(str(e.griglia[:]).encode())
        for dati in (e.terreno, e.foto, e.direzione, e.valido):
            if dati is None:
                h.update(b"None")
            else:
                h.update(str((dati.shape, dati.dtype)).encode())
                h.update(np.ascontiguousarray(dati))
    return h.hexdigest()


def _salva(percorso, dati):
    # Un'interruzione durante la scrittura non deve lasciare una divisione a metà.
    with NamedTemporaryFile(dir=percorso.parent, mode="w", encoding="utf-8") as file:
        json.dump(dati, file, allow_nan=False)
        file.flush()
        percorso.hardlink_to(file.name)


def _valuta(crea, esempi, modi, divisioni, cartella, firma, seme, quota):
    secondi = 0
    voti = {}
    dettagli = []
    inganni = dict.fromkeys(INGANNI, 0)
    ambienti = {nome: {"mancanti": 0, "falsi": 0} for nome in ("bosco", "aperto")}
    for n, (disponibili, prova) in enumerate(divisioni, 1):
        if cartella:
            percorso = cartella / f"divisione-{n}.json"
            if percorso.exists():
                dati = json.loads(percorso.read_text(encoding="utf-8"))
                if dati["firma"] != firma:
                    raise ValueError("Codice o dati cambiati. Scegli una nuova sessione.")
                dettagli.append(dati["divisione"])
                voti.update({i: Voto(**dati["voti"][i]) for i in prova})
                inganni, ambienti = dati["inganni"], dati["ambienti"]
                secondi += dati["secondi"]
                continue
        inizio = perf_counter()
        studio = _riduci(disponibili, quota, seme)
        lezioni = _lezioni(esempi, studio, prova)
        soglia, interni, verifica, punteggi = _soglia(crea, esempi, lezioni, seme)
        allievo = crea()
        allievo.impara(list(lezioni.values()), seme)
        for i in prova:
            e = esempi[i]
            trovate = linee(allievo.guarda(replace(e, disegni=())), e.griglia, soglia)
            voti[i] = vota(e.disegni, trovate, e.riquadro)
            _errori(e, trovate, ambienti, inganni)
        dettagli.append(
            {
                "studio": studio,
                "prova": prova,
                "soglia": soglia,
                "f1_interno": punteggi,
                "studio_interno": interni,
                "verifica": verifica,
            }
        )
        durata = perf_counter() - inizio
        secondi += durata
        if cartella:
            _salva(
                percorso,
                {
                    "firma": firma,
                    "divisione": dettagli[-1],
                    "voti": {i: asdict(voti[i]) for i in prova},
                    "inganni": inganni,
                    "ambienti": ambienti,
                    "secondi": durata,
                },
            )
            print(f"{cartella.name}, divisione {n} salvata in {durata:.1f} s.", flush=True)
    a_sorte = {i: v for i, v in voti.items() if modi[i] == "sorteggiato"}
    return {
        "tutti": _risultato(list(voti.values())),
        "sorteggiati": _risultato(list(a_sorte.values())),
        "voti_sorteggiati": {i: asdict(v) for i, v in a_sorte.items()},
        "pieghe": dettagli,
        "inganni": inganni,
        "ambienti": ambienti,
        "secondi": secondi,
    }, list(a_sorte.values())


def _confronta(risultati):
    candidati = {nome: dati for nome, (dati, _) in risultati.items()}
    if "semplice" in risultati and len(risultati) > 1 and risultati["semplice"][1]:
        base, voti = risultati["semplice"]
        riferimento = np.array([v.f1 for v in ricampiona(voti, SEME)])
        for nome, (dati, altri) in risultati.items():
            if nome == "semplice":
                continue
            scarti = np.array([v.f1 for v in ricampiona(altri, SEME)]) - riferimento
            dati["scarto_f1_sorteggiati"] = {
                "differenza": dati["sorteggiati"]["f1"] - base["sorteggiati"]["f1"],
                "intervallo": np.quantile(scarti, [0.025, 0.975]).tolist(),
            }
    return candidati


def _testo(pagella):
    righe = [
        "# Pagella",
        "",
        f"Studio del {pagella['data']}. Seme {pagella['seme']}.",
        f"Quota delle lezioni disponibili in ogni divisione {pagella['quota']:.0%}.",
        f"Codice `{pagella['versione']}`. Lezioni `{pagella['impronta']}`.",
        "",
        "Il voto sui riquadri sorteggiati misura il risultato senza la scelta di chi insegna.",
        "Gli intervalli al 95% si ottengono ricampionando i riquadri.",
        "",
    ]
    if origine := pagella.get("origine"):
        righe.extend(
            [
                f"Tratti confermati da proposte di un agente: {origine['da_proposta']} su "
                f"{origine['tratti']}. I suggerimenti possono aver influenzato i disegni.",
                "Il voto misura l'accordo con i disegni. La percorribilità si verifica sul posto.",
                "",
            ]
        )
    if "ripassi" in pagella:
        righe.extend(["## Accordo con il ripasso alla cieca", ""])
        for gruppo, valori in pagella["ripassi"].items():
            righe.extend([f"### Primo giro {gruppo.replace('_', ' ')} ({valori['riquadri']})", ""])
            if not valori["riquadri"]:
                righe.extend(["Nessun ripasso concluso in questo gruppo.", ""])
                continue
            for misura, (a, b) in valori["intervalli"].items():
                righe.append(f"- {misura.capitalize()} {valori[misura]:.1%} (da {a:.1%} a {b:.1%})")
            righe.append("")
    for nome, candidato in pagella["candidati"].items():
        righe.extend([f"## {nome}", "", f"Tempo impiegato {candidato['secondi']:.2f} s.", ""])
        soglie = ", ".join(str(p["soglia"]) for p in candidato["pieghe"])
        righe.extend([f"Soglie scelte nelle verifiche interne: {soglie}.", ""])
        for gruppo in ("tutti", "sorteggiati"):
            valori = candidato[gruppo]
            righe.extend([f"### Riquadri {gruppo} ({valori['riquadri']})", ""])
            if not valori["riquadri"]:
                righe.extend(["Nessun voto disponibile.", ""])
                continue
            metri = valori["metri"]
            righe.extend(
                [
                    f"Ritrovati {metri['ritrovati']} m su {metri['disegnati']} m disegnati.",
                    f"Giusti {metri['giusti']} m su {metri['trovati']} m proposti.",
                    "",
                ]
            )
            for misura, (a, b) in valori["intervalli"].items():
                righe.append(f"- {misura.capitalize()} {valori[misura]:.1%} (da {a:.1%} a {b:.1%})")
            righe.append("")
        if scarto := candidato.get("scarto_f1_sorteggiati"):
            basso, alto = scarto["intervallo"]
            righe.extend(
                [
                    f"F1 rispetto a semplice sui riquadri sorteggiati "
                    f"{100 * scarto['differenza']:+.1f} punti percentuali "
                    f"(al 95% da {100 * basso:+.1f} a {100 * alto:+.1f}).",
                    "",
                ]
            )
        righe.extend(["### Errori su tutti i riquadri", ""])
        for ambiente, conteggi in candidato["ambienti"].items():
            righe.append(
                f"- {ambiente.capitalize()}, {conteggi['falsi']} m falsi e "
                f"{conteggi['mancanti']} m mancanti."
            )
        for tipo, metri in candidato["inganni"].items():
            righe.append(f"- {tipo.capitalize()}, {metri} m falsi entro 5 m dal disegno.")
        righe.append("")
    return "\n".join(righe)


def studia(
    candidati: dict[str, Callable[[], Allievo]],
    esempi: Sequence[Esempio],
    modi: dict[str, str],
    uscita: Path,
    *,
    origine: tuple[int, int] | None = None,
    ripassi: dict | None = None,
    suggeriti: set[str] | None = None,
    riprendi: bool = False,
    seme: int = SEME,
    quota: float = 1.0,
) -> dict:
    if not 0 < quota <= 1 or not 0 <= seme < 2**32:
        raise ValueError("Usa 0 < quota ≤ 1 e un seme intero fra 0 e 4294967295.")
    ordinati = sorted(esempi, key=lambda e: e.riquadro.id)
    riquadri = [e.riquadro for e in ordinati]
    controlla(riquadri)
    divisioni = pieghe(riquadri)
    per_id = {e.riquadro.id: e for e in ordinati}
    versione = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    impronta = _impronta(ordinati, modi)
    mosaici = _mosaici(ordinati)
    parametri = (versione, impronta, mosaici, seme, quota, list(candidati))
    firma = hashlib.sha256(str(parametri).encode()).hexdigest()
    risultati = {}
    for nome, crea in candidati.items():
        cartella = uscita / nome if riprendi else None
        if cartella:
            cartella.mkdir(parents=True, exist_ok=True)
        risultati[nome] = _valuta(crea, per_id, modi, divisioni, cartella, firma, seme, quota)
    pagella = {
        "data": datetime.now().astimezone().isoformat(),
        "versione": versione,
        "seme": seme,
        "quota": quota,
        "impronta": impronta,
        "mosaici": mosaici,
        "origine": {"da_proposta": origine[0], "tratti": origine[1]} if origine else None,
        "candidati": _confronta(risultati),
    }
    if ripassi:
        pagella["ripassi"] = _accordo(ripassi, suggeriti or set())
    uscita.mkdir(parents=True, exist_ok=True)
    with (uscita / "pagella.json").open("x", encoding="utf-8") as file:
        file.write(json.dumps(pagella, indent=2, allow_nan=False) + "\n")
    with (uscita / "pagella.md").open("x", encoding="utf-8") as file:
        file.write(_testo(pagella))
    return pagella


def _verifica_pagelle(pagelle, nomi):
    if not pagelle or len({(p["versione"], p["impronta"]) for p in pagelle}) != 1:
        raise ValueError("Servono pagelle con lo stesso codice e le stesse lezioni.")
    if len({p["mosaici"] for p in pagelle}) != 1:
        raise ValueError("Servono gli stessi mosaici per tutte le pagelle.")
    riferimento = None
    for p in pagelle:
        for nome in nomi:
            if nome not in p["candidati"]:
                raise ValueError(f"Manca la pagella di {nome}.")
            dati = p["candidati"][nome]
            prove = [d["prova"] for d in dati["pieghe"]]
            voti = dati["voti_sorteggiati"]
            if not voti:
                raise ValueError("Servono riquadri sorteggiati per confrontare i candidati.")
            chiave = (prove, {i: v["disegnati"] for i, v in voti.items()})
            if riferimento is not None and chiave != riferimento:
                raise ValueError("I riquadri di prova o i disegni non coincidono.")
            riferimento = chiave


def _tre_semi(pagelle):
    if len(pagelle) != 3 or len({p["seme"] for p in pagelle}) != 3:
        raise ValueError("Servono tre semi diversi per ogni quota.")
    return sorted(pagelle, key=lambda p: p["seme"])


def _media(pagelle, nome):
    # Una sola estrazione di riquadri per tutti i semi, le quote e i candidati.
    # Ogni seme dà un F1 sui metri totali. Le repliche non sono nuovi riquadri.
    risultati = []
    for p in pagelle:
        dati = p["candidati"][nome]["voti_sorteggiati"]
        voti = [Voto(**dati[i]) for i in sorted(dati)]
        risultati.append([somma(voti), *ricampiona(voti, SEME)])
    media = {"riquadri": len(voti), "intervalli": {}}
    for misura in ("completezza", "correttezza", "f1"):
        valori = np.array([[getattr(v, misura) for v in serie] for serie in risultati])
        medie = valori.mean(axis=0)
        media[misura] = float(medie[0])
        media["intervalli"][misura] = np.quantile(medie[1:], [0.025, 0.975]).tolist()
    media["f1_per_seme"] = [serie[0].f1 for serie in risultati]
    return media, np.mean([[v.f1 for v in serie] for serie in risultati], axis=0)


def _scarto(f1, riferimento):
    differenze = f1 - riferimento
    return {
        "differenza": float(differenze[0]),
        "intervallo": np.quantile(differenze[1:], [0.025, 0.975]).tolist(),
    }


def confronta(pagelle: Sequence[dict]) -> dict:
    pagelle = _tre_semi(pagelle)
    nomi = list(pagelle[0]["candidati"])
    if any(p["quota"] != 1 or p["candidati"].keys() != set(nomi) for p in pagelle):
        raise ValueError("Confronta gli stessi candidati con tutte le lezioni disponibili.")
    _verifica_pagelle(pagelle, nomi)
    risultati = {nome: _media(pagelle, nome) for nome in nomi}
    if "semplice" in risultati:
        for nome, (dati, f1) in risultati.items():
            if nome != "semplice":
                dati["scarto_f1_sorteggiati"] = _scarto(f1, risultati["semplice"][1])
    for base, nome in combinations(ORDINE[1:], 2):
        if base in risultati and nome in risultati:
            dati, f1 = risultati[nome]
            dati.setdefault("scarti_f1_reti", {})[base] = _scarto(f1, risultati[base][1])
    return {
        "versione": pagelle[0]["versione"],
        "impronta": pagelle[0]["impronta"],
        "mosaici": pagelle[0]["mosaici"],
        "semi": [p["seme"] for p in pagelle],
        "candidati": {nome: dati for nome, (dati, _) in risultati.items()},
    }


def scegli(pagella: dict) -> str:
    """Applica la regola di semplicità ai sorteggiati di confronta."""
    semi = pagella.get("semi", [])
    if len(semi) != 3 or len(set(semi)) != 3:
        raise ValueError("Usa confronta con tre semi diversi prima di scegliere.")
    candidati = pagella["candidati"]
    migliore = "semplice"
    if migliore not in candidati:
        raise ValueError("Per scegliere serve anche il metodo semplice.")
    for nome in ORDINE[1:]:
        if nome not in candidati:
            continue
        dati = candidati[nome]
        if migliore == "semplice":
            scarto = dati["scarto_f1_sorteggiati"]
        else:
            scarto = dati["scarti_f1_reti"][migliore]
        delta = scarto["differenza"]
        if scarto["intervallo"][0] > 0 and (
            delta >= 0.03 or isclose(delta, 0.03, abs_tol=1e-15, rel_tol=0)
        ):
            migliore = nome
    return migliore


def curva(nome: str, pagelle: Sequence[dict], quote=(0.25, 0.5, 0.75, 1.0)) -> dict:
    """Confronta le pagelle di studia a prove fisse e quote crescenti."""
    _verifica_pagelle(pagelle, [nome])
    punti = {}
    precedente = None
    semi = None
    for quota in quote:
        gruppo = _tre_semi([p for p in pagelle if p["quota"] == quota])
        attuali = [p["seme"] for p in gruppo]
        if semi is not None and semi != attuali:
            raise ValueError("Ripeti le quote con gli stessi semi.")
        semi = attuali
        dati, f1 = _media(gruppo, nome)
        if precedente is not None:
            dati["scarto_precedente"] = _scarto(f1, precedente)
        punti[quota] = dati
        precedente = f1
    return punti
