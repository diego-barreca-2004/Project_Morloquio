import json
from dataclasses import replace
from itertools import chain

import numpy as np
import pytest
from rasterio.transform import from_origin

from morloquio import dati, zona
from morloquio.__main__ import main
from morloquio.allievi.semplice import Semplice
from morloquio.esempi import Esempio
from morloquio.pagella import vota
from morloquio.quaderno import Quaderno
from morloquio.studio import pieghe, studia
from morloquio.vie import linee

RIQUADRI = [
    zona.riquadro(b + "-" + n) for b in ("B5", "C2", "C3", "C4", "D4", "D5") for n in ("28", "29")
]


def test_nessun_blocco_di_prova_nello_studio():
    for studio, prova in pieghe(RIQUADRI):
        assert {i[:2] for i in studio}.isdisjoint(i[:2] for i in prova)
        assert studio and prova


def test_nessun_riquadro_di_studio_tocca_la_prova():
    r = [zona.riquadro(i) for i in ["C4-48", "D4-41", "D4-42", "D4-49"]]
    (studio,) = [s for s, p in pieghe(r, 2) if "C4-48" in p]
    assert studio == ["D4-42"]


def test_ogni_riquadro_viene_provato_una_volta():
    divisioni = pieghe(RIQUADRI)
    assert len(divisioni) == 5
    assert sorted(chain.from_iterable(p for _, p in divisioni)) == sorted(r.id for r in RIQUADRI)


def versante(r, colonne=160):
    griglia = from_origin(r.ovest, r.nord, 0.5, 0.5)
    terreno = np.zeros((5, 100, colonne), np.float32)
    terreno[0] = 20 / 45
    terreno[1, 18:24, 10:-10] = 0.6
    terreno[4, :40] = 0.25
    bersaglio = (terreno[1] > 0).astype("uint8")
    via = np.array([[r.ovest + x, r.nord - 10.5] for x in (5, colonne * 0.5 - 5)])
    return Esempio(
        r,
        griglia,
        terreno,
        None,
        bersaglio,
        np.ones_like(terreno[0]),
        (("sentiero", via), ("fosso", via - [0, 25])),
    )


@pytest.fixture
def lezioni():
    return [versante(r) for r in RIQUADRI]


def test_semplice_trova_un_solco_finto(lezioni):
    esempi = lezioni[::2]
    allievo = Semplice()
    allievo.impara(esempi[:-1], 12)
    e = esempi[-1]
    p = allievo.guarda(e)
    assert p.shape == (3, 100, 160) and np.allclose(p.sum(0), 1)
    assert vota(e.disegni, linee(p, e.griglia, 0.5), e.riquadro).f1 > 0.8


def test_una_sola_classe_e_pixel_esclusi(lezioni):
    e = lezioni[0]
    e.peso[e.bersaglio == 1] = 0
    allievo = Semplice()
    allievo.impara([e], 0)
    assert (allievo.guarda(e)[0] == 1).all()


class Lettore:
    nome = "lettore"

    def impara(self, esempi, seme):
        self.blocchi = {e.riquadro.blocco for e in esempi}
        assert self.blocchi

    def guarda(self, e):
        assert e.riquadro.blocco not in self.blocchi
        via = e.terreno[1].copy()
        via[68:74, 10:150] = 0.85
        return np.stack([1 - via, via, np.zeros_like(via)])


def esegui(lezioni, cartella):
    modi = {e.riquadro.id: ("scelto" if i % 2 else "sorteggiato") for i, e in enumerate(lezioni)}
    return studia({"lettore": Lettore}, lezioni, modi, cartella)


def test_stesso_seme_stessa_pagella(lezioni, tmp_path):
    pagelle = []
    for nome in ("prima", "seconda"):
        cartella = tmp_path / nome
        p = esegui(lezioni, cartella)
        assert json.loads((cartella / "pagella.json").read_text()) == p
        assert "sorteggiati" in (cartella / "pagella.md").read_text().lower()
        assert len(p["versione"]) == 40 and p["seme"] == 0
        p.pop("data")
        risultato = p["candidati"]["lettore"]
        assert risultato.pop("secondi") >= 0
        assert risultato["tutti"]["riquadri"] == 12
        assert risultato["sorteggiati"]["riquadri"] == 6
        assert risultato["tutti"]["f1"] == pytest.approx(2 / 3, abs=0.04)
        assert risultato["inganni"]["fosso"] > 700
        assert risultato["ambienti"]["aperto"]["falsi"] > 700
        assert risultato["ambienti"]["bosco"]["falsi"] == 0
        for nome in ("completezza", "correttezza", "f1"):
            assert len(risultato["tutti"]["intervalli"][nome]) == 2
        pagelle.append(p)
    assert pagelle[0] == pagelle[1]


def test_soglia_sopra_nove_decimi_decisa_solo_sulla_verifica(lezioni, tmp_path):
    class Sicuro(Lettore):
        def guarda(self, e):
            via = np.zeros_like(e.peso)
            via[18:24, 10:150] = 0.98
            via[68:74, 10:150] = 0.95
            return np.stack((1 - via, via, np.zeros_like(via)))

    modi = {e.riquadro.id: "sorteggiato" for e in lezioni}
    risultato = studia({"sicuro": Sicuro}, lezioni, modi, tmp_path)["candidati"]["sicuro"]
    for divisione in risultato["pieghe"]:
        assert 0.95 < divisione["soglia"] <= 0.98
        assert divisione["f1_interno"]["0.96"] > divisione["f1_interno"]["0.9"]
        assert set(divisione["verifica"]).isdisjoint(divisione["prova"])


def test_scarto_f1_ricampiona_gli_stessi_riquadri_a_sorte(lezioni, tmp_path):
    lezioni[1].disegni = ()

    class Alternativo(Lettore):
        def guarda(self, e):
            p = super().guarda(e)
            if modi[e.riquadro.id] == "scelto":
                p[0], p[1] = 1, 0
            return p

    modi = {
        e.riquadro.id: ("scelto" if i % 3 == 0 else "sorteggiato") for i, e in enumerate(lezioni)
    }
    p = studia({"semplice": Lettore, "altro": Alternativo}, lezioni, modi, tmp_path)
    a, b = p["candidati"].values()
    assert a["tutti"]["f1"] != b["tutti"]["f1"]
    assert a["sorteggiati"]["intervalli"]["f1"][0] < a["sorteggiati"]["intervalli"]["f1"][1]
    assert b["scarto_f1_sorteggiati"] == {"differenza": 0, "intervallo": [0, 0]}
    assert "rispetto a semplice" in (tmp_path / "pagella.md").read_text()


def test_origine_accanto_ai_voti(lezioni, tmp_path):
    modi = {e.riquadro.id: "scelto" for e in lezioni}
    p = studia({"lettore": Lettore}, lezioni, modi, tmp_path, origine=(24, 24))
    assert p["origine"] == {"da_proposta": 24, "tratti": 24}
    assert "24 su 24" in (tmp_path / "pagella.md").read_text()


def test_accordo_distinto_per_origine_del_primo_giro(lezioni, tmp_path):
    a, b = lezioni[:2]
    primo = [(tipo, punti.tolist()) for tipo, punti in a.disegni]
    secondo = [(tipo, punti.tolist()) for tipo, punti in b.disegni]
    ripassi = {a.riquadro.id: (primo, []), b.riquadro.id: (secondo, secondo)}
    modi = {e.riquadro.id: "scelto" for e in lezioni}
    p = studia(
        {"lettore": Lettore}, lezioni, modi, tmp_path, ripassi=ripassi, suggeriti={a.riquadro.id}
    )
    assert p["ripassi"]["con_proposte"]["f1"] == 0
    assert p["ripassi"]["senza_proposte"]["f1"] == 1
    testo = (tmp_path / "pagella.md").read_text()
    assert "Primo giro con proposte" in testo and "Primo giro senza proposte" in testo


@pytest.mark.parametrize("nome", ["unet-terreno", "unet-foto", "unet-entrambi", "dino"])
def test_gpu_gia_occupata(tmp_path, monkeypatch, capsys, nome):
    monkeypatch.setattr(dati, "RADICE", tmp_path)
    blocco = tmp_path / "runs" / "gpu.lock"
    blocco.parent.mkdir()
    blocco.write_text("altro studio")
    assert main(["studia", "--candidati", nome]) == 1
    assert "occupata" in capsys.readouterr().err
    assert blocco.read_text() == "altro studio"


def test_la_pagella_cambia_impronta_se_cambiano_le_lezioni(lezioni, tmp_path):
    prima = esegui(lezioni, tmp_path / "prima")
    lezioni[0] = replace(lezioni[0], disegni=lezioni[0].disegni[:1])
    seconda = esegui(lezioni, tmp_path / "seconda")
    terza = esegui(lezioni[:-1], tmp_path / "terza")
    assert len({p["impronta"] for p in (prima, seconda, terza)}) == 3


def test_soglia_scelta_senza_la_prova(lezioni, tmp_path):
    prima = esegui(lezioni, tmp_path / "prima")["candidati"]["lettore"]
    esterna = prima["pieghe"][0]
    for e in lezioni:
        if e.riquadro.id in esterna["prova"]:
            e.disegni = ()
    dopo = esegui(lezioni, tmp_path / "dopo")["candidati"]["lettore"]
    assert dopo["pieghe"][0]["soglia"] == esterna["soglia"] <= 0.6
    assert prima["tutti"]["f1"] > dopo["tutti"]["f1"]


@pytest.mark.parametrize(
    "riquadri", [RIQUADRI[:9], [r for r in zona.lezioni() if r.blocco == "C4"][:10]]
)
def test_troppo_poche_lezioni(tmp_path, monkeypatch, capsys, riquadri):
    monkeypatch.setattr(dati, "RADICE", tmp_path)
    q = Quaderno(tmp_path / "privato" / "quaderno.sqlite3")
    for r in riquadri:
        q.completa(r.id, True, "scelto")
    assert main(["studia"]) == 1
    testo = capsys.readouterr().err
    assert "10 riquadri" in testo and "5 blocchi" in testo


@pytest.mark.parametrize("sessione", [None, "prova-1"])
def test_comando_con_quaderno_finto(tmp_path, monkeypatch, sessione):
    from morloquio import esempi

    monkeypatch.setattr(dati, "RADICE", tmp_path)
    monkeypatch.setattr(esempi, "prepara", lambda r, *args: versante(r, colonne=70))
    q = Quaderno(tmp_path / "privato" / "quaderno.sqlite3")
    for r in RIQUADRI[:10]:
        q.completa(r.id, True, "sorteggiato")
    comando = ["studia", "--candidati", "semplice"]
    if sessione:
        comando.extend(["--sessione", sessione, "--seme", "1", "--quota", "0.5"])
    assert main(comando) == 0
    (file,) = (tmp_path / "runs").glob(f"{sessione or '????-??-??-????'}/pagella.json")
    if sessione:
        assert json.loads(file.read_text())["seme"] == 1
        assert json.loads(file.read_text())["quota"] == 0.5
        assert len(list(file.parent.glob("semplice/divisione-*.json"))) == 5
        assert main(comando) == 1
    risultato = json.loads(file.read_text())["candidati"]["semplice"]
    assert risultato["sorteggiati"]["f1"] > 0.8


def test_nessuna_lezione_dal_contorno_di_un_blocco_escluso(lezioni, tmp_path):
    r = zona.riquadro("C4-48")
    bordo = versante(r)
    bordo.griglia = from_origin(r.est - 70, r.nord, 0.5, 0.5)
    bordo.disegni = tuple((tipo, xy + np.array([180, 0])) for tipo, xy in bordo.disegni)
    bordo.bersaglio[:, 140:] = 2
    bordo.terreno[4, :, 140:] = 1
    bordo.foto = np.ones_like(bordo.terreno[:3])
    lezioni.extend([bordo, versante(zona.riquadro("D4-25"))])
    modi = {e.riquadro.id: "scelto" for e in lezioni}
    osservati = []

    class Controllo(Lettore):
        def impara(self, esempi, seme):
            super().impara(esempi, seme)
            for e in esempi:
                if e.riquadro == r and "D4" not in self.blocchi:
                    osservati.append(e)

    studia({"controllo": Controllo}, lezioni, modi, tmp_path / "studio")
    assert len(osservati) >= 2
    for e in osservati:
        assert not e.peso[:, 140:].any()
        assert not e.bersaglio[:, 140:].any()
        assert not e.terreno[:, :, 140:].any()
        assert not e.foto[:, :, 140:].any()
        assert e.foto[:, :, 0].all()
        assert e.peso[:, 0].all()
    assert bordo.peso[:, 140:].all()


def test_mancanti_coerenti_con_le_proposte_escluse(lezioni, tmp_path):
    for e in lezioni:
        via = e.disegni[0][1]
        e.disegni = (("sentiero", via + np.array([0, 4])), ("asfalto", via - [0, 3]))
    risultato = esegui(lezioni, tmp_path / "voti")["candidati"]["lettore"]
    assert risultato["ambienti"]["bosco"]["mancanti"] == 12 * 70


def test_una_seconda_scrittura_non_sovrascrive_la_pagella(lezioni, tmp_path):
    cartella = tmp_path / "stesso-minuto"
    cartella.mkdir()
    file = cartella / "pagella.json"
    file.write_text("studio simultaneo")
    with pytest.raises(FileExistsError):
        esegui(lezioni, cartella)
    assert file.read_text() == "studio simultaneo"


def test_riprende_solo_le_divisioni_concluse_con_gli_stessi_dati(lezioni, tmp_path):
    avvii = []

    class Interrotto(Lettore):
        def impara(self, esempi, seme):
            avvii.append([e.riquadro.id for e in esempi])
            if len(avvii) == 4:
                raise KeyboardInterrupt
            super().impara(esempi, seme)

    modi = {e.riquadro.id: "sorteggiato" for e in lezioni}
    cartella = tmp_path / "turno"
    candidati = {"semplice": Interrotto, "altro": Lettore}
    with pytest.raises(KeyboardInterrupt):
        studia(candidati, lezioni, modi, cartella, riprendi=True)
    assert not (cartella / "pagella.json").exists()
    altre = [replace(e, terreno=e.terreno + 1) for e in lezioni]
    with pytest.raises(ValueError, match="dati"):
        studia(candidati, altre, modi, cartella, riprendi=True)
    ripresa = studia(candidati, lezioni, modi, cartella, riprendi=True)
    assert len(avvii) == 12 and avvii[4:6] == avvii[2:4]
    intera = studia(candidati, lezioni, modi, tmp_path / "intera")
    for p in (intera, ripresa):
        for risultato in p["candidati"].values():
            risultato.pop("secondi")
    assert ripresa["candidati"] == intera["candidati"]


def test_seme_anche_per_la_soglia_e_per_la_ripresa(lezioni, tmp_path):
    avvii = []

    class Controllo(Lettore):
        def impara(self, esempi, seme):
            avvii.append(seme)
            super().impara(esempi, seme)

    modi = {e.riquadro.id: "sorteggiato" for e in lezioni}
    parametri = ({"lettore": Controllo}, lezioni, modi, tmp_path)
    pagella = studia(*parametri, riprendi=True, seme=2)
    assert avvii == [2] * 10
    assert pagella["seme"] == 2
    voti = pagella["candidati"]["lettore"]["voti_sorteggiati"]
    assert set(voti) == set(modi)
    assert sum(v["disegnati"] for v in voti.values()) == 840
    with pytest.raises(ValueError, match="sessione"):
        studia(*parametri, riprendi=True, seme=1)


def test_la_curva_prova_sempre_gli_stessi_riquadri(lezioni, tmp_path, monkeypatch):
    monkeypatch.setattr("morloquio.studio.SOGLIE", (0.5,))
    modi = {e.riquadro.id: "sorteggiato" for e in lezioni}
    prima = [set() for _ in range(5)]
    for quota in (0.25, 0.5, 0.75, 1.0):
        p = studia({"lettore": Lettore}, lezioni, modi, tmp_path / str(quota), quota=quota)
        for n, d in enumerate(p["candidati"]["lettore"]["pieghe"]):
            intera, prova = pieghe(RIQUADRI)[n]
            assert d["prova"] == prova
            assert prima[n] < set(d["studio"]) <= set(intera)
            assert len(d["studio"]) == round(len(intera) * quota)
            assert set(d["studio_interno"] + d["verifica"]) <= set(d["studio"])
            prima[n] = set(d["studio"])


def test_una_lezione_esclusa_dalla_quota_non_insegna_dal_contorno():
    from morloquio.studio import _lezioni

    r = zona.riquadro("C4-28")
    e = versante(r)
    e.griglia = from_origin(r.est - 10, r.nord, 0.5, 0.5)
    e.bersaglio[:, 20:] = 1
    esempi = {r.id: e, "C4-29": versante(zona.riquadro("C4-29"))}
    pochi = _lezioni(esempi, [r.id], [])[r.id]
    assert not pochi.peso[:, 20:].any() and not pochi.bersaglio[:, 20:].any()
    assert pochi.peso[:, 0].all() and e.peso.all()


def test_anche_il_vicino_della_prova_resta_fuori_dal_contorno():
    from morloquio.studio import _lezioni

    esempi = {i: versante(zona.riquadro(i)) for i in ("C4-48", "D4-41", "D4-42")}
    e = esempi["D4-42"]
    e.griglia = from_origin(e.riquadro.ovest - 20, e.riquadro.nord, 0.5, 0.5)
    esempio = _lezioni(esempi, ["D4-42"], ["C4-48"])["D4-42"]
    assert not esempio.peso[:, :40].any()
    assert esempio.peso[:, 60:].all()


def test_quota_minima_con_un_primo_riquadro_adiacente_a_tutti():
    from morloquio.studio import _riduci

    for seme in range(5):
        coppia = _riduci(["D4-41", "C4-40", "D4-49"], 0.25, seme)
        assert coppia == ["C4-40", "D4-49"]


def test_sessione_solo_sotto_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dati, "RADICE", tmp_path)
    assert main(["studia", "--sessione", "../privato"]) == 1
    assert "sessione" in capsys.readouterr().err


def _pagelle(lezioni, tmp_path, monkeypatch):
    monkeypatch.setattr("morloquio.studio.SOGLIE", (0.5,))
    modi = {e.riquadro.id: "sorteggiato" for e in lezioni}
    lezioni[0].disegni = ()

    class Variabile(Lettore):
        def impara(self, esempi, seme):
            super().impara(esempi, seme)
            self.seme = seme

        def guarda(self, e):
            p = super().guarda(e)
            if self.seme == 1:
                p[0], p[1] = 1, 0
            return p

    return [
        studia(
            {"semplice": Variabile, "rete": Variabile},
            lezioni,
            modi,
            tmp_path / f"{seme}-{quota}",
            seme=seme,
            quota=quota,
        )
        for quota in (0.5, 1.0)
        for seme in (2, 0, 1)
    ]


def test_tre_semi_media_degli_f1_e_scarto_appaiato(lezioni, tmp_path, monkeypatch):
    from morloquio.studio import confronta, curva

    pagelle = _pagelle(lezioni, tmp_path, monkeypatch)
    for p in pagelle:
        rete = p["candidati"]["rete"]
        rete["voti_sorteggiati"] = dict(reversed(rete["voti_sorteggiati"].items()))
    c = confronta(pagelle[3:])
    assert c["semi"] == [0, 1, 2]
    rete = c["candidati"]["rete"]
    f1 = pagelle[3]["candidati"]["rete"]["sorteggiati"]["f1"]
    assert f1 > 0
    assert rete["f1_per_seme"] == [f1, 0, f1]
    assert rete["f1"] == pytest.approx(2 * f1 / 3)
    assert rete["intervalli"]["f1"][0] < rete["intervalli"]["f1"][1]
    assert rete["scarto_f1_sorteggiati"]["intervallo"] == [0, 0]
    punti = curva("rete", pagelle, quote=(0.5, 1.0))
    assert punti[1.0]["f1"] == rete["f1"]
    assert punti[1.0]["scarto_precedente"]["intervallo"] == [0, 0]


def test_la_curva_rifiuta_confronti_spaiati(lezioni, tmp_path, monkeypatch):
    from morloquio.studio import confronta, curva

    pagelle = _pagelle(lezioni, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="semi"):
        confronta([pagelle[3], pagelle[4], pagelle[3]])
    with pytest.raises(ValueError, match="semi"):
        curva("rete", pagelle[:-1], quote=(0.5, 1.0))
    pagelle[0]["impronta"] = "altre lezioni"
    with pytest.raises(ValueError, match="lezioni"):
        curva("rete", pagelle, quote=(0.5, 1.0))
    pagelle[0]["impronta"] = pagelle[1]["impronta"]
    pagelle[0]["mosaici"] = "rilievo diverso"
    with pytest.raises(ValueError, match="mosaici"):
        curva("rete", pagelle, quote=(0.5, 1.0))
    pagelle[0]["mosaici"] = pagelle[1]["mosaici"]
    pagelle[0]["candidati"]["rete"]["pieghe"][0]["prova"] = []
    with pytest.raises(ValueError, match="prova"):
        curva("rete", pagelle, quote=(0.5, 1.0))


def _confronto(punti):
    """Ogni riquadro ha 100 m disegnati e 100 proposti, con F1 in centesimi."""
    from morloquio.studio import confronta

    candidati = {}
    for nome, valori in punti.items():
        voti = {
            str(i): dict(disegnati=100, trovati=100, ritrovati=n, giusti=n)
            for i, n in enumerate(valori)
        }
        candidati[nome] = {"pieghe": [{"prova": list(voti)}], "voti_sorteggiati": voti}
    return confronta(
        [
            dict(versione="v", impronta="i", mosaici="m", seme=s, quota=1, candidati=candidati)
            for s in range(3)
        ]
    )


def test_vince_il_semplice_se_lo_scarto_e_fortuna():
    from morloquio.studio import scegli

    assert scegli(_confronto({"semplice": [60] * 20, "unet-terreno": [62] * 20})) == "semplice"
    # Dieci punti in più, ma basta non estrarre il primo riquadro per perderli tutti.
    c = _confronto({"semplice": [60] * 4, "unet-terreno": [100, 60, 60, 60]})
    assert c["candidati"]["unet-terreno"]["scarto_f1_sorteggiati"]["intervallo"][0] == 0
    assert scegli(c) == "semplice"


@pytest.mark.parametrize(("base", "rete"), [(60, 70), (67, 70)])
def test_vince_il_complesso_se_lo_scarto_e_solido(base, rete):
    from morloquio.studio import scegli

    c = _confronto({"semplice": [base] * 20, "unet-terreno": [rete] * 20})
    assert scegli(c) == "unet-terreno"


def test_scegli_confronta_col_migliore_finora_in_ordine_di_semplicita():
    from morloquio.studio import scegli

    c = _confronto(
        {
            "dino": [76] * 20,
            "unet-foto": [100] * 20,
            "unet-entrambi": [75] * 20,
            "unet-terreno": [70] * 20,
            "semplice": [60] * 20,
        }
    )
    assert scegli(c) == "unet-entrambi"


def test_dino_deve_battere_la_rete_sugli_stessi_riquadri():
    from morloquio.studio import scegli

    punti = {
        "semplice": [30] * 4,
        "unet-terreno": [60, 50, 80, 90],
        "unet-entrambi": [61, 51, 81, 91],
        "dino": [100, 50, 80, 90],
    }
    assert scegli(_confronto(punti)) == "unet-terreno"
    punti["dino"] = [65, 55, 85, 95]
    assert scegli(_confronto(punti)) == "dino"


def test_scegli_richiede_tre_semi_e_il_semplice():
    from morloquio.studio import scegli

    with pytest.raises(ValueError, match="semi"):
        scegli({"seme": 0, "candidati": {"semplice": {}}})
    with pytest.raises(ValueError, match="semplice"):
        scegli(_confronto({"unet-terreno": [60] * 20}))
