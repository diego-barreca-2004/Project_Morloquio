"""Giro completo della pagina in un browser vero, senza rete e senza dati LiDAR.

uv sync --all-groups && uv run playwright install chromium && uv run pytest tests/test_pagina.py
"""

import json
import threading
from http.server import ThreadingHTTPServer

import pytest
from test_nuvola import CHIAVE, Cassetto

from morloquio import tessere, zona
from morloquio.lezioni import FILE, PAGINE, Tavolo, descrizione_zona
from morloquio.nuvola import Nuvola, SportelloDelSito
from morloquio.quaderno import Quaderno

playwright = pytest.importorskip("playwright.sync_api")

SORTEGGIATO = "D6-25"
GPX = """<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><name>Prova</name><trkseg>
<trkpt lat="38.0750" lon="15.6760"><time>2026-05-01T08:00:00Z</time>
<extensions><battito>151</battito></extensions></trkpt>
<trkpt lat="38.0765" lon="15.6790"/></trkseg></trk></gpx>"""


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            finestra = p.chromium.launch()
        except playwright.Error as errore:
            pytest.skip(f"Manca il browser delle prove: {errore}")
        yield finestra
        finestra.close()


@pytest.fixture
def tavolo(tmp_path):
    server = Tavolo(0, Quaderno(tmp_path / "quaderno.sqlite3"), (SORTEGGIATO,))
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


class Pagina:
    def __init__(self, browser, server):
        self.server, self.errori = server, []
        self.p = browser.new_page(viewport={"width": 1440, "height": 860})
        self.p.set_default_timeout(5_000)
        self.p.on("pageerror", lambda e: self.errori.append(str(e)))
        self.p.on("console", lambda m: m.type == "error" and self.errori.append(m.text))
        self.p.route(
            "**/{foto,rilievo}/**",
            lambda r: r.fulfill(body=tessere.VUOTA, content_type="image/png"),
        )
        self.p.goto(f"http://127.0.0.1:{server.server_port}")
        self.p.wait_for_selector("#guarda:not([hidden])")

    def clicca(self, x, y, doppio=False):
        """Clic sulla mappa, con x e y da 0 a 1."""
        q = self.p.locator("#mappa").bounding_box()
        gesto = self.p.mouse.dblclick if doppio else self.p.mouse.click
        gesto(q["x"] + q["width"] * x, q["y"] + q["height"] * y)
        self.p.wait_for_timeout(60)

    def disegna(self, *punti):
        self.p.click("#disegna")
        for x, y in punti:
            self.clicca(x, y)

    def testo(self, dove):
        return self.p.inner_text(dove)

    def attendi(self, dove, contiene):
        playwright.expect(self.p.locator(dove)).to_contain_text(contiene)


@pytest.fixture
def pagina(browser, tavolo):
    aperta = Pagina(browser, tavolo)
    yield aperta
    aperta.p.close()


VIA = (0.40, 0.47), (0.45, 0.47), (0.49, 0.49)


def test_disegna_descrivi_salva_togli(pagina, tavolo):
    p = pagina.p
    pagina.disegna(*VIA)
    prima = pagina.testo("#metri")
    p.click("#indietro")
    assert pagina.testo("#metri") != prima
    pagina.clicca(0.51, 0.52, doppio=True)
    assert p.is_visible("#scheda") and not p.is_visible("#passaggio")
    p.click("#salva")
    pagina.attendi("#messaggio", "Scegli che cos'è")
    p.click("#tipi >> text=Pista o strada sterrata")
    p.click("text=Ci sono passato")
    p.click("#salva")
    pagina.attendi("#messaggio", "mese e anno")
    p.fill("[name=quando]", "2026-05")
    p.click("#passaggio >> text=Sì")
    p.click("#salva")
    pagina.attendi("#messaggio", "Salvato")
    (tratto,) = tavolo.quaderno.tratti()
    assert (tratto["tipo"], tratto["quando"], tratto["percorribile"]) == (
        "sterrata",
        "2026-05",
        "si",
    )
    pagina.clicca(0.425, 0.47)
    pagina.attendi("#testo-scelto", "Ci si passa a piedi")
    p.click("#azione-scelto")
    pagina.attendi("#messaggio", "Tratto tolto")
    assert tavolo.quaderno.tratti() == [] and not [e for e in pagina.errori if "400" not in e]


def test_di_un_inganno_non_si_chiede_se_ci_si_passa(pagina):
    pagina.disegna(*VIA)
    pagina.p.click("#fine")
    pagina.p.click("#tipi >> text=Fosso o ruscello")
    pagina.p.click("text=Me l'ha detto chi lo conosce")
    assert not pagina.p.is_visible("#passaggio")


def test_riquadri_finiti_scelti_e_a_caso(pagina, tavolo):
    pagina.clicca(0.42, 0.56)
    nome = pagina.testo("#nome-scelto").removeprefix("Riquadro ")
    pagina.p.click("#azione-scelto")
    pagina.attendi("#avanzamento", "1 di 10 scelti")
    pagina.p.click("#acaso")
    pagina.attendi("#nome-scelto", SORTEGGIATO)
    pagina.p.click("#azione-scelto")
    pagina.attendi("#avanzamento", "1 di 10 a caso")
    assert tavolo.quaderno.completi() == {nome: "scelto", SORTEGGIATO: "sorteggiato"}
    pagina.p.click("#azione-scelto")
    pagina.attendi("#messaggio", "riaperto")
    assert tavolo.quaderno.completi() == {nome: "scelto"}


def test_solo_tastiera_e_bozza_ritrovata(pagina):
    p = pagina.p
    p.focus("#disegna")
    p.keyboard.press("d")
    for _ in range(3):
        p.keyboard.press("Enter")
        p.keyboard.press("ArrowRight")
        p.wait_for_timeout(350)
    lunga = pagina.testo("#metri")
    p.keyboard.press("Backspace")
    assert pagina.testo("#metri") not in ("0 m", lunga)
    p.reload()
    pagina.attendi("#messaggio", "ritrovato")
    p.keyboard.press("f")
    assert p.evaluate("document.activeElement.value") == "sentiero"
    p.keyboard.press("Escape")
    assert p.is_visible("#guarda") and p.evaluate("localStorage.length") == 0
    p.keyboard.press("r")
    assert p.get_attribute("#rilievo", "aria-pressed") == "true"


def test_traccia_gpx(pagina, tavolo):
    def carica(contenuto):
        file = {"name": "giro.gpx", "mimeType": "application/gpx+xml", "buffer": contenuto}
        pagina.p.set_input_files("#gpx", file)

    with pagina.p.expect_request("**/traccia") as spedita:
        carica(GPX.encode())
    assert "38.0765" in spedita.value.post_data and "battito" not in spedita.value.post_data
    pagina.attendi("#tracce", "Prova")
    carica(b"ciao")
    pagina.attendi("#messaggio", "non è un GPX")
    pagina.p.click("#tracce button")
    playwright.expect(pagina.p.locator("#tracce li")).to_have_count(0)
    assert tavolo.quaderno.tracce() == []


def test_zona_d_esame_chiusa(pagina):
    ovest, sud = zona.angolo("C5")
    ((lon, lat),) = zona.in_gradi([(ovest + 1_000, sud + 1_000)])
    pagina.p.evaluate(f"void mappa.setView([{lat}, {lon}], 16, {{animate: false}})")
    pagina.clicca(0.5, 0.5)
    pagina.attendi("#messaggio", "sigillata")
    pagina.disegna((0.5, 0.5))
    pagina.attendi("#messaggio", "sigillata")
    assert pagina.testo("#metri") == "0 m"


def test_non_parte_nessuna_richiesta_di_foto_che_tocca_il_sigillo(pagina):
    # Anche una tessera centrata fuori potrebbe mostrare un pezzo del bordo.
    richieste = []
    pagina.p.on("request", lambda r: richieste.append(r.url) if "/foto/" in r.url else None)
    pagina.p.evaluate("void mappa.setZoom(15, {animate: false})")
    pagina.p.wait_for_timeout(200)
    assert richieste
    for url in richieste:
        z, x, y = map(int, url.rsplit("/", 3)[-3:])
        assert not pagina.p.evaluate(
            """([z, x, y]) => {
                const bordo = L.latLngBounds(mappa.unproject([256*x, 256*y], z),
                    mappa.unproject([256*(x+1), 256*(y+1)], z));
                return zona.esame.some(b => bordo.intersects(L.latLngBounds(b.bordo)));
            }""",
            [z, x, y],
        )


def test_scarica_le_lezioni(pagina):
    with pagina.p.expect_download() as scaricato:
        pagina.p.click("#esporta")
    contenuto = json.loads(scaricato.value.path().read_text())
    assert contenuto["type"] == "FeatureCollection"


def test_quando_qualcosa_non_risponde(pagina):
    pagina.p.route("**/foto/**", lambda r: r.abort())
    pagina.p.evaluate("void mappa.setZoom(15, { animate: false })")
    pagina.attendi("#messaggio", "La foto non arriva")
    pagina.p.evaluate("void mappa.setZoom(17, { animate: false })")
    pagina.p.route("**/tratto", lambda r: r.abort())
    pagina.disegna(*VIA)
    pagina.p.click("#fine")
    pagina.p.click("#tipi >> text=Pista o strada sterrata")
    pagina.p.click("#salva")
    pagina.attendi("#messaggio", "Il programma non risponde")
    pagina.p.click("#riprendi")
    assert pagina.testo("#metri") != "0 m"


def salva_senza_risposta(pagina):
    """Il tratto arriva al quaderno ma la risposta si perde, come succede con poco campo."""

    def perdi(strada):
        strada.fetch()
        strada.abort()

    pagina.p.route("**/tratto", perdi)
    pagina.disegna(*VIA)
    pagina.p.click("#fine")
    pagina.p.click("#tipi >> text=Pista o strada sterrata")
    pagina.p.click("#salva")
    pagina.attendi("#messaggio", "disegno resta qui")
    pagina.p.unroute("**/tratto")


def test_risposta_persa_e_salvataggio_ripetuto(pagina, tavolo):
    salva_senza_risposta(pagina)
    pagina.p.click("#salva")
    pagina.attendi("#messaggio", "Salvato")
    assert len(tavolo.quaderno.tratti()) == 1


def test_risposta_persa_e_pagina_riaperta(pagina, tavolo):
    salva_senza_risposta(pagina)
    pagina.p.reload()
    pagina.p.wait_for_selector("#guarda:not([hidden])")
    assert len(tavolo.quaderno.tratti()) == 1
    assert pagina.p.evaluate("localStorage.length") == 0


DA_CONFERMARE = {
    "sterrata": [(20, 200), (120, 200), (230, 200)],
    "incerto": [(20, 125), (230, 125)],
    "fosso": [(20, 60), (230, 60)],
}


def punti(riquadro, metri):
    dove = zona.riquadro(riquadro)
    return [list(p) for p in zona.in_gradi([(dove.ovest + x, dove.sud + y) for x, y in metri])]


def proponi(quaderno, riquadro, linee=DA_CONFERMARE):
    pronte = [{"tipo": t, "punti": punti(riquadro, m)} for t, m in linee.items()]
    quaderno.proponi(riquadro, pronte)


@pytest.fixture
def pagina_con_proposte(browser, tavolo):
    proponi(tavolo.quaderno, SORTEGGIATO)
    proponi(tavolo.quaderno, "D6-36")
    aperta = Pagina(browser, tavolo)
    yield aperta
    assert aperta.errori == []
    aperta.p.close()


def tocca_metri(pagina, x, y):
    ((lon, lat),) = punti(SORTEGGIATO, [(x, y)])
    posto = pagina.p.evaluate(f"mappa.latLngToContainerPoint([{lat}, {lon}])")
    q = pagina.p.locator("#mappa").bounding_box()
    pagina.p.mouse.click(q["x"] + posto["x"], q["y"] + posto["y"])
    pagina.p.wait_for_timeout(60)


def tipi(tavolo):
    return sorted((t["tipo"], t["proposta"]) for t in tavolo.quaderno.tratti())


def test_un_tocco_conferma_tutto_e_porta_al_riquadro_dopo(pagina_con_proposte, tavolo):
    pagina = pagina_con_proposte
    pagina.attendi("#nome-scelto", SORTEGGIATO)
    pagina.attendi("#testo-scelto", "non so, 1 linea")
    assert not pagina.p.is_visible("#controlla"), "un solo bottone arancione per volta"
    pagina.p.evaluate("scegli(null)")
    pagina.p.click("text=Controlla i riquadri pronti (2)")
    pagina.p.click("text=Conferma 3 linee")
    pagina.attendi("#messaggio", f"{SORTEGGIATO} finito")
    pagina.attendi("#nome-scelto", "D6-36")
    assert tipi(tavolo) == [("fosso",) * 2, ("incerto",) * 2, ("sterrata",) * 2]
    assert tavolo.quaderno.completi() == {SORTEGGIATO: "sorteggiato"}
    pagina.p.click("text=Conferma 3 linee")
    pagina.attendi("#messaggio", "altri da controllare")
    assert not pagina.p.is_visible("#controlla") and tavolo.quaderno.proposte() == []


def test_si_corregge_una_linea_e_se_ne_toglie_un_altra(pagina_con_proposte, tavolo):
    pagina, p = pagina_con_proposte, pagina_con_proposte.p
    pagina.attendi("#nome-scelto", SORTEGGIATO)
    tocca_metri(pagina, 70, 126)
    pagina.attendi("#nome-scelto", "Linea 2 di 3")
    p.select_option("#tipo-proposta", label="Sentiero")
    p.click("text=Avanti")
    pagina.attendi("#nome-scelto", "Linea 3 di 3")
    p.select_option("#tipo-proposta", label="Niente, toglila")
    p.reload()
    p.click("text=Conferma 2 linee, togline 1")
    pagina.attendi("#messaggio", "finito")
    assert tipi(tavolo) == [("sentiero", "incerto"), ("sterrata", "sterrata")]


def test_una_per_una_da_tastiera(pagina_con_proposte):
    pagina, p = pagina_con_proposte, pagina_con_proposte.p
    p.focus("#passo")
    p.keyboard.press("Enter")
    for n in (1, 2, 3):
        pagina.attendi("#nome-scelto", f"Linea {n} di 3")
        p.focus("#azione-scelto")
        p.keyboard.press("Enter")
    pagina.attendi("#nome-scelto", SORTEGGIATO)
    p.click("#nascondi")
    pagina.attendi("#nascondi", "Mostra")
    tocca_metri(pagina, 70, 126)
    pagina.attendi("#nome-scelto", SORTEGGIATO)


def test_si_aggiunge_una_via_che_parte_da_una_linea_proposta(pagina_con_proposte, tavolo):
    pagina, p = pagina_con_proposte, pagina_con_proposte.p
    pagina.attendi("#nome-scelto", SORTEGGIATO)
    p.click("#disegna")
    tocca_metri(pagina, 120, 200)
    tocca_metri(pagina, 120, 160)
    assert pagina.testo("#metri") == "40 m"
    p.click("#fine")
    p.click("#tipi >> text=Sentiero")
    p.click("#salva")
    pagina.attendi("#messaggio", "Salvato")
    p.click("text=Conferma 3 linee")
    pagina.attendi("#messaggio", "finito")
    assert ("sentiero", None) in {(t["tipo"], t["proposta"]) for t in tavolo.quaderno.tratti()}


def test_conferma_senza_rete_non_perde_le_correzioni(pagina_con_proposte, tavolo):
    pagina, p = pagina_con_proposte, pagina_con_proposte.p
    p.click("#passo")
    p.select_option("#tipo-proposta", label="Niente, toglila")
    p.click("#passo")
    p.route("**/proposte/conferma", lambda r: r.abort())
    p.click("text=Conferma 2 linee, togline 1")
    pagina.attendi("#messaggio", "non risponde")
    p.unroute("**/proposte/conferma")
    p.click("text=Conferma 2 linee, togline 1")
    pagina.attendi("#messaggio", "finito")
    assert len(tavolo.quaderno.tratti()) == 2
    pagina.errori.clear()


@pytest.fixture
def sito():
    """Il sito in piccolo: pagine aperte a tutti, il resto dietro la chiave."""

    class Prova(SportelloDelSito):
        nuvola, chiave, ordine = Nuvola(Cassetto()), CHIAVE, (SORTEGGIATO,)

        def origine(self):
            return f"http://{self.headers['Host']}"

        def do_GET(self):
            if self.path in FILE:
                nome, mime = FILE[self.path]
                return self.rispondi((PAGINE / nome).read_bytes(), mime)
            if self.path == "/zona":
                return self.rispondi(descrizione_zona())
            return super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), Prova) as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()


def test_si_entra_con_il_link_personale(browser, sito):
    contesto = browser.new_context()
    contesto.set_default_timeout(5_000)
    p = contesto.new_page()
    p.route("**/{foto,rilievo}/**", lambda r: r.fulfill(body=tessere.VUOTA))
    casa = f"http://127.0.0.1:{sito.server_port}/"
    messaggio = playwright.expect(p.locator("#messaggio"))
    p.goto(casa)
    messaggio.to_contain_text("link personale")
    with p.expect_response("**/entra") as risposta:
        p.goto(f"{casa}#chiave=sbagliata")
    assert risposta.value.status == 401
    messaggio.to_contain_text("link personale")
    p.goto(f"{casa}#chiave={CHIAVE}")
    p.wait_for_selector("#guarda:not([hidden])")
    assert p.url == casa, "la chiave non resta nella barra dell'indirizzo"
    assert CHIAVE not in p.evaluate("document.cookie + JSON.stringify(localStorage)")
    p.goto(casa)
    p.wait_for_selector("#guarda:not([hidden])")
    contesto.close()


def test_si_disegna_con_le_dita(browser, tavolo):
    contesto = browser.new_context(
        viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
    )
    contesto.set_default_timeout(5_000)
    p = contesto.new_page()
    p.route("**/{foto,rilievo}/**", lambda r: r.fulfill(body=tessere.VUOTA))
    p.goto(f"http://127.0.0.1:{tavolo.server_port}")
    p.tap("#disegna")
    assert "Tocca" in p.inner_text("#disegno")
    q = p.locator("#mappa").bounding_box()
    for x, y in ((0.3, 0.4), (0.5, 0.45), (0.7, 0.6)):
        p.touchscreen.tap(q["x"] + q["width"] * x, q["y"] + q["height"] * y)
        p.wait_for_timeout(400)
    p.tap("#fine")
    p.tap("#tipi >> text=Pista o strada sterrata")
    p.tap("#salva")
    playwright.expect(p.locator("#messaggio")).to_contain_text("Salvato")
    assert len(tavolo.quaderno.tratti()[0]["punti"]) == 3
    contesto.close()


@pytest.mark.parametrize("misura", [(390, 844), (720, 430)])
def test_telefono_e_ingrandimento_doppio(pagina, tavolo, misura):
    p = pagina.p
    proponi(tavolo.quaderno, SORTEGGIATO)
    p.set_viewport_size(dict(zip(("width", "height"), misura, strict=True)))
    p.reload()
    p.wait_for_selector("#guarda:not([hidden])")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    piccoli = p.evaluate("""
        [...document.querySelectorAll('button, .file, a, summary, label, select')]
        .filter((e) => e.offsetParent && !e.closest('.leaflet-control-attribution'))
        .filter((e) => e.getBoundingClientRect().height < 44).map((e) => e.id || e.textContent)""")
    assert piccoli == []
    if misura == (390, 844):
        sotto = p.locator("#azione-scelto").bounding_box()
        assert sotto["y"] + sotto["height"] <= 700, "si conferma senza scorrere la pagina"


@pytest.mark.parametrize("larghezza", [1440, 390, 320])
def test_ripasso_alla_cieca_con_bozza_separata(pagina, tavolo, monkeypatch, larghezza):
    p, q = pagina.p, tavolo.quaderno
    assert not p.is_visible("#ripassa")
    with monkeypatch.context() as m:
        m.setattr("morloquio.quaderno.adesso", lambda: "2020-01-01T00:00:00+00:00")
        q.completa(SORTEGGIATO, True, "sorteggiato")
    proponi(q, "D6-36")
    p.set_viewport_size({"width": larghezza, "height": 844})
    p.reload()
    p.wait_for_selector("#ripassa")
    p.focus("#ripassa")
    p.keyboard.press("Enter")
    p.wait_for_selector("#ripasso")
    pagina.attendi("#ripasso", "I tuoi vecchi disegni sono nascosti apposta")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert p.evaluate("""() => {
        const bordo = finiti.getLayers()[0].getBounds();
        return mappa.latLngToContainerPoint(bordo.getSouthWest()).y < viste.offsetTop;
    }""")
    assert not p.is_visible("#azione-scelto") and not p.is_visible("#esporta")
    assert not p.is_visible("#acaso") and not p.is_visible("#ripassa")
    assert p.evaluate("proposte.getLayers().length + linee.getLayers().length") == 0
    bozza = json.dumps({"nome": "a" * 32, "punti": [[38.07, 15.67], [38.071, 15.67]]})
    p.evaluate("b => localStorage.setItem('morloquio-bozza', b)", bozza)
    p.reload()
    p.wait_for_selector("#disegna")
    assert not p.is_visible("#disegno")
    p.click("#disegna")
    tocca_metri(pagina, 80, 120)
    tocca_metri(pagina, 170, 120)
    p.reload()
    pagina.attendi("#messaggio", "ritrovato")
    p.click("#fine")
    p.click("#tipi >> text=Sentiero")
    p.click("#salva")
    pagina.attendi("#messaggio", "Salvato")
    assert p.evaluate("linee.getLayers().length") == 2 and not q.tratti()
    p.click("#fine-ripasso")
    pagina.attendi("#messaggio", "Ripasso finito")
    assert p.evaluate("localStorage.getItem('morloquio-bozza')") == bozza
    assert p.is_visible("#esporta") and not p.is_visible("#ripassa")
    assert q.ripassi()[SORTEGGIATO][1][0][0] == "sentiero"
    assert pagina.errori == []
