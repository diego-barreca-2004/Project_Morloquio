import json
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from morloquio import zona
from morloquio.quaderno import Quaderno, Rifiuto

RIQUADRO = zona.riquadro("C4-37")


def punti(*metri):
    return [
        list(p) for p in zona.in_gradi([(RIQUADRO.ovest + x, RIQUADRO.sud + y) for x, y in metri])
    ]


def tratto(**cambi):
    base = {
        "id": uuid.uuid4().hex,
        "tipo": "sentiero",
        "fonte": "visto",
        "quando": "",
        "percorribile": "non_so",
        "nota": "",
        "punti": punti((10, 10), (110, 10)),
    }
    return base | cambi


@pytest.fixture
def quaderno(tmp_path):
    return Quaderno(tmp_path / "quaderno.sqlite3")


def test_salva_misura_ed_esporta(quaderno):
    d = tratto()
    quaderno.salva(d)
    quaderno.salva(d)
    assert [t["id"] for t in quaderno.tratti()] == [d["id"]]
    assert quaderno.tratti()[0]["metri"] == pytest.approx(100, abs=0.1)
    linea = quaderno.esporta()["features"][0]
    assert linea["geometry"] == {"type": "LineString", "coordinates": d["punti"]}
    assert linea["properties"]["tipo"] == "sentiero"


def test_stesso_nome_dati_diversi(quaderno):
    d = tratto()
    quaderno.salva(d)
    with pytest.raises(Rifiuto, match="già salvato"):
        quaderno.salva(d | {"tipo": "fosso"})


def test_ritirato_non_si_esporta_ma_resta_nella_storia(quaderno, tmp_path):
    d = tratto()
    quaderno.salva(d)
    quaderno.ritira(d["id"])
    assert quaderno.tratti() == [] and quaderno.esporta()["features"] == []
    with sqlite3.connect(tmp_path / "quaderno.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM tratti").fetchone() == (1,)


@pytest.mark.parametrize(
    "cambi",
    [
        {"id": "x"},
        {"tipo": "autostrada"},
        {"fonte": "strava"},
        {"percorribile": "forse"},
        {"nota": "x" * 501},
        {"nota": 3},
        {"punti": []},
        {"punti": punti((1, 1))},
        {"punti": [[15.6, float("nan")], [15.6, 38.0]]},
        {"punti": [[15.6, 38.0, 3], [15.6, 38.0]]},
        {"punti": [["15.6", 38.0], [15.6, 38.0]]},
        {"punti": punti((1, 1), (2, 2))},
        {"punti": [[180, 84.9], [-180, -84.9]]},
        {"punti": [[105, 0], [105, 0.01]]},
        {"punti": punti((10, 10), (110, 10)) * 1001},
        {"fonte": "passato"},
        {"fonte": "passato", "quando": "2199-01"},
        {"fonte": "passato", "quando": "2026-13"},
        {"fonte": "visto", "quando": "2026-05"},
        {"fonte": "visto", "percorribile": "si"},
        {"tipo": "fosso", "fonte": "passato", "quando": "2026-05", "percorribile": "si"},
    ],
)
def test_rifiuti(quaderno, cambi):
    with pytest.raises(Rifiuto):
        quaderno.salva(tratto(**cambi))
    assert quaderno.tratti() == []


def test_passaggio_di_persona(quaderno):
    quaderno.salva(tratto(fonte="passato", quando="2026-05", percorribile="si"))
    assert quaderno.tratti()[0]["percorribile"] == "si"


def test_zona_d_esame_sigillata(quaderno):
    dentro = zona.riquadro(f"{sorted(zona.esame())[0]}-30")
    centro = dentro.ovest + 125, dentro.sud + 125
    linea = [list(p) for p in zona.in_gradi([centro, (centro[0] + 60, centro[1])])]
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.salva(tratto(punti=linea))
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.completa(dentro.id, True, "scelto")


def test_linea_che_scavalca_un_blocco_d_esame(quaderno):
    """Due estremi in riquadri di lezione, ma il segmento attraversa C5."""
    ovest, est = zona.riquadro("B5-31"), zona.riquadro("D5-27")
    assert not zona.sigillato(ovest.ovest, ovest.sud) and not zona.sigillato(est.ovest, est.sud)
    linea = [list(p) for p in zona.in_gradi([(ovest.ovest, ovest.sud), (est.ovest, est.sud)])]
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.salva(tratto(punti=linea))


def test_riquadri_completi_e_riaperti(quaderno):
    quaderno.completa("C4-37", True, "scelto")
    quaderno.completa("C4-38", True, "sorteggiato")
    quaderno.completa("C4-37", False, "scelto")
    assert quaderno.completi() == {"C4-38": "sorteggiato"}
    assert quaderno.esporta()["riquadri_completi"] == {"C4-38": "sorteggiato"}
    for sbagliato in [("C4-99", True, "scelto"), ("C4-1", 1, "scelto"), ("C4-1", True, "boh")]:
        with pytest.raises(Rifiuto):
            quaderno.completa(*sbagliato)


def test_copie_di_sicurezza(tmp_path):
    q = Quaderno(tmp_path / "quaderno.sqlite3")
    q.salva(tratto())
    copia = q.copia()
    assert Quaderno(copia).tratti() == q.tratti()
    for _ in range(25):
        q.copia()
    assert len(list((tmp_path / "copie").iterdir())) == 20


@pytest.fixture
def sito(tmp_path):
    return Quaderno(tmp_path / "sito.sqlite3")


def storia(q):
    with sqlite3.connect(q.percorso) as db:
        tabelle = ("tratti", "riquadri", "tracce")
        return [db.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in tabelle]


def test_unisce_i_disegni_di_due_quaderni(quaderno, sito):
    qui, li = tratto(), tratto()
    quaderno.salva(qui)
    sito.salva(li)
    sito.aggiungi_traccia("giro", "", [[[15.6, 38.0], [15.7, 38.1]]])
    quaderno.unisci(sito.percorso)
    assert {t["id"] for t in quaderno.tratti()} == {qui["id"], li["id"]}
    assert quaderno.tracce() == [], "le tracce GPS sono dati personali e restano sul sito"
    prima = storia(quaderno)
    quaderno.unisci(sito.percorso)
    assert storia(quaderno) == prima


def test_un_tratto_ritirato_da_una_parte_resta_ritirato(quaderno, sito):
    a, b = tratto(), tratto()
    for q in (quaderno, sito):
        q.salva(a)
        q.salva(b)
    sito.ritira(a["id"])
    quaderno.ritira(b["id"])
    quaderno.unisci(sito.percorso)
    assert quaderno.tratti() == []


def test_vale_l_ultima_parola_su_un_riquadro(quaderno, sito):
    sito.completa("C4-37", True, "scelto")
    quaderno.completa("C4-37", True, "scelto")
    quaderno.completa("C4-37", False, "scelto")
    quaderno.unisci(sito.percorso)
    assert quaderno.completi() == {}
    sito.completa("C4-38", True, "sorteggiato")
    quaderno.unisci(sito.percorso)
    assert quaderno.completi() == {"C4-38": "sorteggiato"}


def test_un_disegno_nella_zona_d_esame_non_entra_dal_sito(quaderno, sito):
    sito.salva(tratto())
    ovest, sud = zona.angolo(sorted(zona.esame())[0])
    linea = [list(p) for p in zona.in_gradi([(ovest + 900, sud + 900), (ovest + 990, sud + 900)])]
    with sqlite3.connect(sito.percorso) as db:
        ((corpo,),) = db.execute("SELECT corpo FROM tratti").fetchall()
        falso = json.dumps(json.loads(corpo) | {"punti": linea})
        db.execute("INSERT INTO tratti VALUES (?, '', NULL, 90, ?)", ("a" * 32, falso))
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.unisci(sito.percorso)
    assert quaderno.tratti() == []


def proposta(tipo="sentiero", *metri):
    return {"tipo": tipo, "punti": punti(*(metri or ((10, 10), (110, 10))))}


@pytest.fixture
def proposte(quaderno):
    """Tre linee da controllare: una giusta, una da correggere, una da togliere."""
    quaderno.proponi(
        "C4-37",
        [
            proposta("sterrata"),
            proposta("sentiero", (10, 60), (90, 60)),
            proposta("fosso", (10, 90), (90, 90)),
        ],
    )
    return [p["id"] for p in quaderno.proposte()]


def test_una_proposta_non_insegna_niente_finche_nessuno_la_conferma(quaderno, proposte):
    assert [(p["riquadro"], p["tipo"]) for p in quaderno.proposte()] == [
        ("C4-37", "sterrata"),
        ("C4-37", "sentiero"),
        ("C4-37", "fosso"),
    ]
    assert quaderno.tratti() == [] and quaderno.esporta()["features"] == []


def test_conferma_corregge_e_toglie(quaderno, proposte):
    giusta, sbagliata, inventata = proposte
    decise = {giusta: "sterrata", sbagliata: "muretto", inventata: None}
    for _ in range(2):  # la risposta si può perdere: ripremere non cambia niente
        quaderno.conferma("C4-37", decise)
        assert quaderno.proposte() == []
        assert {t["id"]: (t["tipo"], t["proposta"]) for t in quaderno.tratti()} == {
            giusta: ("sterrata", "sterrata"),
            sbagliata: ("muretto", "sentiero"),
        }
    assert {t["fonte"] for t in quaderno.tratti()} == {"visto"}
    quaderno.salva(tratto())
    esportate = [e["properties"]["proposta"] for e in quaderno.esporta()["features"]]
    assert esportate == ["sterrata", "sentiero", None], "si deve sapere chi ha disegnato"


def test_non_si_conferma_quello_che_non_si_e_visto(quaderno, proposte):
    a, b, c = proposte
    tutte = dict.fromkeys(proposte, "fosso")
    for sbagliate in ({}, None, {a: "fosso", b: "fosso"}, tutte | {"f" * 32: "fosso"}):
        with pytest.raises(Rifiuto, match="Ricarica"):
            quaderno.conferma("C4-37", sbagliate)
    with pytest.raises(Rifiuto):
        quaderno.conferma("C4-37", tutte | {c: "autostrada"})
    assert len(quaderno.proposte()) == 3 and quaderno.tratti() == []


def test_proposte_nuove_al_posto_delle_vecchie(quaderno, proposte):
    prima = quaderno.percorso.read_bytes()
    uguali = [{c: p[c] for c in ("tipo", "punti")} for p in quaderno.proposte()]
    quaderno.proponi("C4-37", uguali)
    assert quaderno.percorso.read_bytes() == prima
    quaderno.proponi("C4-37", [uguali[1], proposta("altro", (10, 150), (90, 150))])
    assert [p["tipo"] for p in quaderno.proposte()] == ["sentiero", "altro"]
    quaderno.completa("C4-37", True, "scelto")
    with pytest.raises(Rifiuto, match="finito"):
        quaderno.proponi("C4-37", uguali)


def test_proposte_rifiutate(quaderno):
    ovest, sud = zona.angolo(sorted(zona.esame())[0])
    esame = [list(p) for p in zona.in_gradi([(ovest + 900, sud + 900), (ovest + 990, sud + 900)])]
    for linea in (
        proposta("sentiero", (10, 10), (300, 10)),
        proposta("autostrada"),
        {"tipo": "sentiero", "punti": esame},
        {"tipo": "sentiero"},
        "sentiero",
    ):
        with pytest.raises(Rifiuto):
            quaderno.proponi("C4-37", [linea])
    for linee in ([], None, "abc"):
        with pytest.raises(Rifiuto):
            quaderno.proponi("C4-37", linee)
    with pytest.raises(Rifiuto, match="sconosciuto"):
        quaderno.proponi("C4-99", [proposta()])
    assert quaderno.proposte() == []


def test_a_casa_arriva_anche_che_cosa_era_sbagliato(quaderno, sito):
    sito.proponi("C4-37", [proposta("sterrata"), proposta("fosso", (10, 90), (90, 90))])
    a, b = (p["id"] for p in sito.proposte())
    quaderno.unisci(sito.percorso)
    assert quaderno.proposte() == [], "quelle da controllare restano sul sito"
    sito.conferma("C4-37", {a: "sterrata", b: None})
    for _ in range(2):
        quaderno.unisci(sito.percorso)
        with sqlite3.connect(quaderno.percorso) as db:
            assert db.execute("SELECT id FROM proposte ORDER BY rowid").fetchall() == [(a,), (b,)]
    assert [(t["id"], t["proposta"]) for t in quaderno.tratti()] == [(a, "sterrata")]


def test_un_quaderno_di_prima_delle_proposte_si_legge_ancora(quaderno, sito):
    sito.salva(tratto())
    with sqlite3.connect(sito.percorso) as db:
        db.execute("DROP TABLE proposte")
    quaderno.unisci(sito.percorso)
    assert len(quaderno.tratti()) == 1 and len(Quaderno(sito.percorso).tratti()) == 1


def test_un_quaderno_vecchio_si_legge_ancora(quaderno, sito):
    vecchio = tratto()
    corpo = {k: v for k, v in vecchio.items() if k != "id"}
    with sqlite3.connect(sito.percorso) as db:
        db.execute(
            "INSERT INTO tratti VALUES (?, '', NULL, 100, ?)",
            (vecchio["id"], json.dumps(corpo, sort_keys=True)),
        )
    quaderno.unisci(sito.percorso)
    for q in (quaderno, sito):
        assert q.tratti()[0]["giro"] == 1
        q.salva(vecchio)
        assert len(q.tratti()) == 1


def test_il_ripasso_aspetta_un_giorno(quaderno, monkeypatch):
    ora = datetime.now(UTC)
    monkeypatch.setattr("morloquio.quaderno.adesso", lambda: ora.isoformat())
    quaderno.completa("C4-43", True, "sorteggiato")
    assert quaderno.da_ripassare(ora + timedelta(hours=24, microseconds=-1)) is None
    with pytest.raises(Rifiuto):
        quaderno.completa("C4-43", False, "ripasso")
    ora += timedelta(hours=24)
    assert quaderno.da_ripassare(ora) == "C4-43"
    quaderno.completa("C4-43", False, "scelto")
    assert quaderno.da_ripassare(ora) is None
    quaderno.completa("C4-43", True, "scelto")
    assert quaderno.da_ripassare(ora) is None


def test_ripasso_due_per_modo_in_ordine_di_impronta(quaderno, monkeypatch):
    ora = datetime.now(UTC)
    monkeypatch.setattr("morloquio.quaderno.adesso", lambda: ora.isoformat())
    for n in range(34, 40):
        quaderno.completa(f"C4-{n}", True, "scelto" if n < 37 else "sorteggiato")
    ora += timedelta(hours=25)
    for nome in ("C4-37", "C4-38", "C4-36", "C4-34"):
        assert quaderno.da_ripassare(ora) == nome
        quaderno.completa(nome, False, "ripasso")
        assert quaderno.da_ripassare(ora) is None
        ora += timedelta(seconds=1)
        quaderno.completa(nome, True, "ripasso")
        assert quaderno.ripassi()[nome] == ([], [])
    assert quaderno.da_ripassare(ora) is None
    assert len(quaderno.completi()) == 6
    quaderno.completa("C4-37", False, "scelto")
    assert quaderno.da_ripassare(ora) is None


def test_riaprire_non_azzera_la_quota_dei_ripassi(quaderno, monkeypatch):
    ora = datetime.now(UTC)
    monkeypatch.setattr("morloquio.quaderno.adesso", lambda: ora.isoformat())
    for nome in ("C4-34", "C4-35", "C4-36"):
        quaderno.completa(nome, True, "sorteggiato")
    ora += timedelta(hours=25)
    for _ in range(2):
        scelto = quaderno.da_ripassare(ora)
        quaderno.completa(scelto, False, "ripasso")
        quaderno.completa(scelto, True, "ripasso")
        quaderno.completa(scelto, False, "scelto")
    assert quaderno.da_ripassare(ora) is None


def test_il_ripasso_non_entra_nelle_lezioni(quaderno, sito, monkeypatch):
    primo = tratto(punti=punti((-30, 20), (280, 20)))
    sito.salva(primo)
    sito.salva(tratto(punti=punti((300, 30), (380, 30))))
    with monkeypatch.context() as m:
        m.setattr("morloquio.quaderno.adesso", lambda: "2020-01-01T00:00:00+00:00")
        sito.completa(RIQUADRO.id, True, "scelto")
    prima = sito.esporta()
    sito.completa(RIQUADRO.id, False, "ripasso")
    secondo = tratto(giro=2, tipo="fosso")
    sito.salva(secondo)
    assert sito.ripassi() == {}
    quaderno.unisci(sito.percorso)
    assert quaderno.ripasso_in_corso() == RIQUADRO.id
    sito.completa(RIQUADRO.id, True, "ripasso")
    quaderno.unisci(sito.percorso)
    assert quaderno.unisci(sito.percorso) == 0
    for q in (quaderno, sito):
        assert q.ripasso_in_corso() is None
        assert q.esporta() == prima and all(t["giro"] == 1 for t in q.tratti())
        assert q.ripassi()[RIQUADRO.id] == (
            [("sentiero", zona.in_metri(primo["punti"]))],
            [("fosso", zona.in_metri(secondo["punti"]))],
        )
        assert q.ripassi_con_proposte() == set()


@pytest.mark.parametrize("giro", [0, 2, 3, 1.0, True, None, "1"])
def test_niente_secondo_giro_senza_ripasso(quaderno, giro):
    with pytest.raises(Rifiuto):
        quaderno.salva(tratto(giro=giro))
