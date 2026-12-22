# Primo allievo: piano di lavoro

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** un comando, `morloquio studia`, che dalle lezioni disegnate addestra tre candidati e scrive una pagella onesta su blocchi mai visti.

**Architecture:** ogni riquadro finito diventa un `Esempio` (terreno, foto, bersaglio, pesi). Ogni candidato è un `Allievo` con due metodi, `impara` e `guarda`. Le probabilità diventano linee, le linee si confrontano in metri con i disegni. Lo studio divide i riquadri per blocco, così nessun candidato viene provato vicino a dove ha studiato.

**Tech Stack:** Python 3.12, numpy, scipy, rasterio, scikit-image, scikit-learn, PyTorch (gruppo `rete`), pytest.

**Spec:** [PIANO.md](../../../PIANO.md), fase 2, e le regole di [AGENTS.md](../../../AGENTS.md).

## Global Constraints

- Le mappe rivali non entrano in nessun punto di questo piano. `morloquio/muro.py` resta l'unica porta verso internet.
- Nessun esempio, previsione o immagine dentro `zona.sigillato`.
- Solo licenze aperte. scikit-image e scikit-learn sono BSD-3-Clause, PyTorch è BSD-3-Clause, DINOv2 è Apache-2.0. Ogni peso già addestrato si aggiunge a `fonti.toml` prima di scaricarlo. Niente pesi ImageNet: i termini di quei dati non sono aperti.
- Passo della griglia 0,5 m. Contorno di 64 m intorno a ogni riquadro. Tolleranza della pagella 5 m.
- Un solo lavoro alla volta sulla scheda grafica.
- Stesso seme, stesso risultato. Ogni pagella riporta semi, versione del codice (`git rev-parse HEAD`) e impronta sha256 delle lezioni usate.
- Le prove usano dati finti e girano senza `data/` e senza `privato/`. Tutte insieme restano sotto il minuto.
- Commit in italiano senza righe di attribuzione, sul ramo `ricerca`.

## Review Focus

1. Un riquadro finito senza nessuna via, il caso più comune fra quelli a sorte: deve valere come lezione su dove non c'è niente, senza divisioni per zero (Task 1 e 3).
2. Una via che attraversa il bordo del riquadro: conta solo la parte dentro, e il contorno non deve insegnare che fuori non c'è niente (Task 1 e 3).
3. Buchi nel LiDAR dentro il contorno: quei pixel pesano zero e i calcoli non producono `nan` (Task 3).
4. Foto mancante, o spostata di oltre 2 m rispetto al LiDAR: il programma si ferma e dice quale riquadro, non addestra su un quadrato nero o storto (Task 6).
5. Una lezione ritirata o aggiunta fra due studi: le due pagelle si distinguono dall'impronta delle lezioni (Task 5).

## Ordine

I Task 1-5 non aspettano né le lezioni né le foto: si costruiscono con dati finti mentre chi insegna disegna. Il Task 6 aspetta le foto. I Task 7 e 8 aspettano almeno 20 riquadri finiti.

---

### Task 1: La pagella

**Files:**
- Create: `morloquio/pagella.py`
- Test: `tests/test_pagella.py`

**Interfaces:**
- Consumes: `zona.Riquadro`.
- Produces: `Linea = tuple[str, np.ndarray]`, cioè il tipo e i punti UTM di forma `(n, 2)`. Le linee disegnate usano i tipi di `quaderno.TIPI`, quelle trovate usano `"naturale"` o `"asfalto"`.
  `Voto(disegnati, ritrovati, trovati, giusti)` in metri, con le proprietà `completezza`, `correttezza`, `f1`.
  `vota(vere: Sequence[Linea], trovate: Sequence[Linea], riquadro: Riquadro, tolleranza: float = 5.0) -> Voto`, `somma(voti: Iterable[Voto]) -> Voto`, `margine(voti: Sequence[Voto], seme: int = 0, giri: int = 1000) -> tuple[float, float]`.

Il voto riguarda le vie naturali, cioè `sentiero` e `sterrata`. Le linee si leggono un punto al metro e si tagliano sul riquadro. Un punto è ritrovato, o giusto, se dall'altra parte c'è una via naturale entro la tolleranza. I punti trovati vicino a una linea `asfalto` o `incerto` non contano né bene né male.

- [ ] **Step 1: scrivi le prove**

```python
R = zona.riquadro("C4-44")

def via(*xy, tipo="naturale"):
    return tipo, np.array([(R.ovest + x, R.sud + y) for x, y in xy], float)

VERA = via((20, 50), (220, 50), tipo="sentiero")

def test_linea_identica():
    v = vota([VERA], [via((20, 50), (220, 50))], R)
    assert v.completezza == v.correttezza == v.f1 == 1
    assert v.disegnati == pytest.approx(200, abs=1)

def test_tolleranza_di_cinque_metri():
    assert vota([VERA], [via((20, 54), (220, 54))], R).f1 == 1
    assert vota([VERA], [via((20, 57), (220, 57))], R).f1 == 0

def test_meta_strada():
    v = vota([VERA], [via((20, 50), (120, 50))], R)
    assert v.completezza == pytest.approx(0.525, abs=0.02) and v.correttezza == 1

def test_fuori_dal_riquadro_non_conta():
    v = vota([via((-100, 50), (100, 50), tipo="sterrata")], [via((-100, 50), (100, 50))], R)
    assert v.disegnati == pytest.approx(100, abs=1) and v.trovati == pytest.approx(100, abs=1)

def test_asfalto_e_incerto_non_spostano_il_voto():
    vere = [VERA, via((20, 150), (220, 150), tipo="incerto"), via((20, 200), (220, 200), tipo="asfalto")]
    v = vota(vere, [via((20, y), (220, y)) for y in (50, 150, 200)], R)
    assert v.f1 == 1 and v.trovati == pytest.approx(200, abs=1)

def test_un_inganno_segnato_come_via_e_un_errore():
    v = vota([via((20, 50), (220, 50), tipo="fosso")], [via((20, 50), (220, 50))], R)
    assert (v.disegnati, v.giusti, v.correttezza) == (0, 0, 0)

def test_riquadro_vuoto():
    assert vota([], [], R).f1 == 1
    assert vota([], [via((20, 50), (220, 50))], R).f1 == 0
    assert vota([VERA], [], R).f1 == 0

def test_margine_ricampiona_i_riquadri():
    voti = [Voto(100, 90, 100, 90)] * 5 + [Voto(100, 10, 100, 10)] * 5
    basso, alto = margine(voti)
    assert basso < somma(voti).f1 < alto and margine(voti) == (basso, alto)
```

- [ ] **Step 2:** `uv run pytest tests/test_pagella.py -q`. Atteso: errore di importazione.
- [ ] **Step 3:** implementa con `scipy.spatial.cKDTree`. Con zero metri disegnati `completezza` vale 1, con zero metri trovati `correttezza` vale 1. `f1` è la media armonica, e vale 0 se la somma è 0.
- [ ] **Step 4:** ripeti il comando. Atteso: tutte superate.
- [ ] **Step 5:** commit `Pagella: chilometri ritrovati e giusti`.

---

### Task 2: Il ripasso alla cieca

**Files:**
- Modify: `morloquio/quaderno.py`, `morloquio/sportello.py`, `web/index.html`, `web/lezioni.js`
- Test: `tests/test_quaderno.py`, `tests/test_lezioni.py`, `tests/test_pagina.py`

**Interfaces:**
- Consumes: `pagella.vota`.
- Produces: `Quaderno.da_ripassare(oggi: datetime) -> str | None`, `Quaderno.ripassi() -> dict[str, tuple[list[Linea], list[Linea]]]` (primo e secondo disegno, in metri).
  `Quaderno.tratti()` e `Quaderno.esporta()` restituiscono solo il primo giro. Un tratto ha il campo `giro`, 1 oppure 2. I tratti salvati prima di questa modifica valgono 1. `MODI` guadagna `"ripasso"`. `Quaderno.unisci` porta sul computer anche i ripassi fatti sul sito, che alla fine va ripubblicato.

Serve a sapere quanto chi insegna va d'accordo con sé stesso: è il massimo che si può chiedere alla rete. Si ripassano 4 riquadri: 2 `scelto` e 2 `sorteggiato`, quelli finiti da almeno 24 ore che vengono prima nell'ordine sha256 di `morloquio-ripasso-1/{id}`. Durante il ripasso i vecchi disegni di quel riquadro non si vedono, nemmeno nella risposta di `/stato`. Lo stesso vale per le proposte: nel ripasso si disegna sempre da zero. Se il primo giro era una proposta confermata (`proposta` non vuota), l'accordo si riporta a parte, perché misura anche quanto il suggerimento ha pesato.

- [ ] **Step 1: scrivi le prove**

```python
def test_il_ripasso_aspetta_un_giorno(quaderno): ...
    # finito adesso: da_ripassare(adesso) is None; da_ripassare(adesso + 25 ore) == "C4-43"
def test_il_ripasso_non_entra_nelle_lezioni(quaderno): ...
    # un tratto con giro=2: tratti() e esporta() non lo contengono, ripassi()["C4-43"][1] sì
def test_un_quaderno_vecchio_si_legge_ancora(quaderno): ...
    # riga inserita in SQL con il corpo senza "giro": tratti() la restituisce con giro 1
def test_durante_il_ripasso_lo_stato_nasconde_i_vecchi_disegni(tavolo): ...
    # GET /stato con ripasso in corso: nessun tratto con punti dentro il riquadro
```

- [ ] **Step 2:** eseguile e controlla che falliscano per il motivo giusto.
- [ ] **Step 3:** implementa. Nella pagina il pulsante «Ripassa un riquadro» compare solo quando `da_ripassare` risponde, e il pannello dice: «Disegna di nuovo tutto quello che vedi. I tuoi vecchi disegni sono nascosti apposta».
- [ ] **Step 4:** `uv run pytest -q`, poi guarda la pagina nel browser. Atteso: tutte superate.
- [ ] **Step 5:** commit `Ripasso alla cieca di quattro riquadri`.

---

### Task 3: Dalle lezioni agli esempi

**Files:**
- Create: `morloquio/esempi.py`
- Test: `tests/test_esempi.py`

**Interfaces:**
- Consumes: `Quaderno.tratti()`, `Quaderno.completi()`, i mosaici di `dati.PRONTI`.
- Produces:
  `PASSO = 0.5`, `CONTORNO = 64`, `CLASSI = ("niente", "naturale", "asfalto")`, `TERRENO = ("pendenza", "cavita", "ripiano", "locale", "vegetazione")`.
  `Esempio(riquadro, griglia: Affine, terreno: float32 (5, 756, 756), foto: float32 (3, 756, 756) | None, bersaglio: uint8 (756, 756), peso: float32 (756, 756))`.
  `prepara(riquadro: Riquadro, tratti: list[dict], completi: Collection[str], dtm: Path, dsm: Path, foto: Path | None = None) -> Esempio`.

Bersaglio e pesi, distanza in metri dalla linea disegnata:

| Tipo | Classe entro | Non conta fino a | Peso |
|---|---|---|---|
| `sentiero` | naturale, 1,5 | 4 | 1 |
| `sterrata` | naturale, 2 | 4,5 | 1 |
| `asfalto` | asfalto, 3 | 6 | 1 |
| `fosso`, `muretto`, `altro` | niente, 3 | | 3 |
| `incerto` | non conta, 5 | | 0 |

Una via vince su un inganno. Dentro i riquadri finiti tutto il resto è `niente` con peso 1. Fuori contano solo le linee disegnate, il resto pesa 0. Dove manca il LiDAR il peso è 0 e i canali valgono 0.

Canali del terreno, calcolati a 1 m e poi portati a 0,5 m: pendenza in gradi diviso 45; `cavita`, per ognuna di 12 direzioni la media lungo 21 m al centro meno la media delle due strisce parallele a 3 m, cambiata di segno, si tiene la massima, tagliata a ±0,5 m e divisa per 0,5; `ripiano`, nella stessa direzione, 1 meno il rapporto fra pendenza trasversale al centro e fuori, fra 0 e 1; `locale`, quota meno media gaussiana con sigma 10 m, tagliata a ±2 m e divisa per 2; `vegetazione`, DSM meno DTM fra 0 e 20 m, diviso 20.

- [ ] **Step 1: scrivi le prove**, con un versante finto inclinato di 20 gradi e un solco dritto profondo 30 cm e largo 1,5 m

```python
def test_forme_e_numeri_finiti(): ...          # forme esatte, np.isfinite ovunque
def test_la_cavita_si_accende_sul_solco(): ... # canale "cavita" > 0.4 sul solco, < 0.1 a 15 m
def test_distanze_e_pesi(): ...                # a 1 m classe 1 peso 1; a 3 m peso 0; a 10 m classe 0 peso 1; su un fosso peso 3
def test_riquadro_vuoto_ma_finito(): ...       # bersaglio tutto 0, peso 1 dentro il riquadro e 0 fuori
def test_riquadro_non_finito(): ...            # peso 0 lontano dalle linee
def test_buco_nel_lidar(): ...                 # peso 0 e canali 0 nel buco, niente nan intorno
def test_niente_esempi_nella_zona_d_esame():   # zona.riquadro("C5-30") -> ValueError
```

- [ ] **Step 2:** eseguile. Atteso: errore di importazione.
- [ ] **Step 3:** implementa. Le strisce orientate si calcolano con `scipy.ndimage.convolve` e 12 nuclei fissi.
- [ ] **Step 4:** ripeti. Atteso: tutte superate.
- [ ] **Step 5:** commit `Esempi: terreno, bersaglio e pesi`.

---

### Task 4: Dalle probabilità alle linee

**Files:**
- Create: `morloquio/vie.py`
- Test: `tests/test_vie.py`

**Interfaces:**
- Produces: `linee(probabilita: np.ndarray, griglia: Affine, soglia: float, minimo: float = 20.0) -> list[Linea]`. `probabilita` ha forma `(3, H, W)` nell'ordine di `CLASSI`.

- [ ] **Step 1: scrivi le prove**

```python
def test_una_striscia_diventa_una_linea(): ...     # striscia larga 3 m e lunga 100: una linea, 100 ± 4 m
def test_un_incrocio_diventa_piu_linee(): ...      # croce: 4 linee che si toccano entro 1 m
def test_i_pezzetti_spariscono(): ...              # macchia di 10 m: nessuna linea
def test_un_buco_piccolo_si_chiude(): ...          # interruzione di 2 m: una linea sola
def test_il_tipo_e_quello_piu_probabile(): ...     # "asfalto" se la classe 2 supera la 1 lungo la linea
def test_niente_sopra_la_soglia(): ...             # lista vuota
```

- [ ] **Step 2:** eseguile. Atteso: errore di importazione.
- [ ] **Step 3:** implementa: somma delle classi 1 e 2, soglia con isteresi (`soglia` e `soglia / 2`), chiusura di 1,5 m, `skimage.morphology.skeletonize`, tracciamento del grafo fra incroci ed estremi, scarto delle componenti sotto `minimo`, semplificazione a 0,5 m.
- [ ] **Step 4:** ripeti. Atteso: tutte superate.
- [ ] **Step 5:** commit `Vie: dalle probabilità alle linee`.

---

### Task 5: Il primo candidato e lo studio a blocchi

Alla fine di questo task `morloquio studia` funziona da capo a fondo, senza rete neurale.

**Files:**
- Create: `morloquio/allievi/__init__.py`, `morloquio/allievi/semplice.py`, `morloquio/studio.py`
- Modify: `morloquio/__main__.py`
- Test: `tests/test_studio.py`

**Interfaces:**
- Consumes: `Esempio`, `linee`, `vota`, `somma`, `margine`.
- Produces: protocollo `Allievo` con `nome: str`, `impara(esempi: Sequence[Esempio], seme: int) -> None`, `guarda(esempio: Esempio) -> np.ndarray` di forma `(3, H, W)` a somma 1.
  `pieghe(riquadri: Sequence[Riquadro], quante: int = 5) -> list[tuple[list[str], list[str]]]`, studio e prova.
  `studia(candidati: dict[str, Callable[[], Allievo]], esempi: Sequence[Esempio], modi: dict[str, str], uscita: Path) -> dict`, che scrive `pagella.json` e `pagella.md`.

`semplice` usa i canali del terreno, più la loro media lungo 21 m nella direzione della cavità, dentro `HistGradientBoostingClassifier`, con al massimo 200.000 pixel per studio bilanciati per classe.

`pieghe` tiene insieme tutti i riquadri di un blocco e toglie dallo studio quelli che toccano un riquadro di prova, anche in diagonale. La soglia si sceglie con una divisione interna allo studio, fra 0,1 e 0,9 a passi di 0,1, per l'`f1` più alto.

La pagella riporta per ogni candidato completezza, correttezza e `f1` con margine al 95%, su tutti i riquadri e sui soli `sorteggiato`, che danno il voto onesto. Riporta anche gli errori per tipo di inganno e per bosco o terreno aperto, con vegetazione media lungo la linea sopra o sotto 2 m. Riporta il tempo impiegato.

- [ ] **Step 1: scrivi le prove**

```python
def test_nessun_blocco_di_prova_nello_studio(): ...    # insiemi di blocchi disgiunti in ogni piega
def test_nessun_riquadro_di_studio_tocca_la_prova(): ... # C4-48 in prova: D4-41 non studia, D4-42 sì
def test_ogni_riquadro_viene_provato_una_volta(): ...    # l'unione delle prove è l'elenco, senza doppioni
def test_semplice_trova_un_solco_finto(): ...          # 6 versanti finti, f1 > 0.8 su quello escluso
def test_stesso_seme_stessa_pagella(tmp_path): ...     # json uguali, tolti data e tempi
def test_la_pagella_cambia_impronta_se_cambiano_le_lezioni(tmp_path): ...
def test_troppo_poche_lezioni(tmp_path): ...           # sotto 10 riquadri finiti in 5 blocchi: messaggio chiaro, codice 1
```

- [ ] **Step 2:** eseguile. Atteso: errore di importazione.
- [ ] **Step 3:** implementa e aggiungi `morloquio studia [--candidati semplice,...]`, che scrive in `runs/AAAA-MM-GG-HHMM/`.
- [ ] **Step 4:** `uv run pytest -q`. Atteso: tutte superate.
- [ ] **Step 5:** se le lezioni ci sono, esegui `uv run morloquio studia` e riporta i numeri in `HANDOFF.md`. Commit `Studio a blocchi con il primo candidato`.

---

### Task 6: La foto aerea originale

**Files:**
- Modify: `morloquio/dati.py`, `morloquio/__main__.py`, `morloquio/esempi.py`, `docs/DATI.md`
- Test: `tests/test_dati.py`, `tests/test_esempi.py`

**Interfaces:**
- Produces: `prepara_foto(fogli: Path, uscita: Path = PRONTI) -> Path`, che scrive `data/pronti/foto.tif`: 3 bande `uint8`, 0,5 m, UTM 33N, una quarta banda di validità. Comando `morloquio prepara-foto <cartella>`.

I GeoTIFF li chiede una persona dal geoportale, come spiegato in `docs/DATI.md`. Il sistema di coordinate si legge dal file, non si dà per scontato.

- [ ] **Step 1: scrivi le prove**

```python
def test_due_foto_in_sistemi_diversi(tmp_path): ...   # EPSG:32633 e EPSG:3004, stesso punto entro 1 pixel
def test_foto_mancante_per_un_riquadro(tmp_path): ... # prepara(...) -> ValueError con il nome del riquadro
def test_foto_spostata_per_un_riquadro(tmp_path): ... # spostata di 3 m: prepara(...) -> ValueError con nome e metri
def test_lo_scostamento_fra_foto_e_lidar(): ...       # scostamento() su immagini finte spostate di 3 m -> 3 ± 0.5
```

- [ ] **Step 2:** eseguile e controlla che falliscano.
- [ ] **Step 3:** implementa. `scostamento(foto, dsm) -> float` misura in metri lo spostamento con `skimage.registration.phase_cross_correlation` sui bordi. Se `prepara` riceve una foto e lo spostamento supera 2 m, si ferma con un `ValueError`. I candidati che usano solo il terreno passano `foto=None` e non se ne accorgono.
- [ ] **Step 4:** prove, poi il comando sui file veri. Guarda due riquadri a occhio.
- [ ] **Step 5:** commit `Foto AGEA originali per lo studio`.

---

### Task 7: La rete piccola, con uno e due occhi

**Files:**
- Create: `morloquio/allievi/unet.py`
- Modify: `pyproject.toml` (gruppo `rete` con `torch`, dall'indice ufficiale PyTorch con CUDA 13 o successivo)
- Test: `tests/test_unet.py`

**Interfaces:**
- Produces: `UNet(occhi: Literal["terreno", "foto", "entrambi"], passi: int = 3000, larghezza: int = 24)`, un `Allievo`. Nomi in pagella: `unet-terreno`, `unet-foto`, `unet-entrambi`.

U-Net a 4 livelli da zero. Ritagli da 384 pixel, metà centrati su una via e metà a caso, con specchi, rotazioni di 90 gradi e variazioni di luce solo sulla foto. Perdita: entropia incrociata pesata con `peso`, più Dice sulla classe naturale. AdamW, 1e-3, discesa a coseno, precisione mista. Con due occhi, a caso il 20% delle volte si spegne la foto o il terreno, così la rete non si affida a uno solo.

- [ ] **Step 1: scrivi le prove**

```python
def test_i_pixel_che_non_contano_non_insegnano(): ...  # cambiare il bersaglio dove peso == 0 non cambia la perdita
def test_impara_un_solo_riquadro(): ...                # larghezza 8, 150 passi su CPU: f1 > 0.8 su quello stesso
def test_probabilita_a_somma_uno(): ...                # forma (3, 756, 756), somma 1 ± 1e-5 in ogni pixel
def test_un_occhio_ignora_l_altro(): ...               # occhi="terreno": stessa uscita con foto diverse
```

- [ ] **Step 2:** eseguile. Atteso: errore di importazione.
- [ ] **Step 3:** implementa. Se la scheda grafica è occupata (`runs/gpu.lock`) il comando lo dice ed esce.
- [ ] **Step 4:** prove, poi `uv run morloquio studia --candidati semplice,unet-terreno,unet-foto,unet-entrambi`.
- [ ] **Step 5:** commit `Rete piccola con uno e due occhi`.

---

### Task 8: Il terzo candidato, la curva e la scelta

**Files:**
- Create: `morloquio/allievi/dino.py`
- Modify: `morloquio/studio.py`, `fonti.toml`, `HANDOFF.md`, `PIANO.md`
- Test: `tests/test_dino.py`, `tests/test_studio.py`

**Interfaces:**
- Produces: `Dino()`, un `Allievo` che tiene fermo DINOv2 ViT-S/14 sulla foto, unisce i canali del terreno e addestra solo la testa. `curva(nome: str, ..., quote=(0.25, 0.5, 0.75, 1.0)) -> dict`. `scegli(pagella: dict) -> str`.

DINOv2 lo pubblica Meta, ma è un modello generico di immagini: non è la mappa delle strade di Meta, che resta un rivale vietato. I pesi si scaricano con `muro.scarica` dal sito indicato nella repo ufficiale `facebookresearch/dinov2`, dopo aver ricontrollato che la licenza sia ancora Apache-2.0 e aver aggiunto la voce in `fonti.toml`.

`scegli` parte dal più semplice, nell'ordine `semplice`, `unet-terreno`, `unet-entrambi`, `dino`. Passa a uno più complesso solo se il suo `f1` è più alto di almeno 0,03 e l'intervallo al 95% della differenza, ricampionando gli stessi riquadri, sta sopra zero. `unet-foto` non concorre: serve solo a sapere quanto si perde dove il LiDAR manca, in vista della fase 5.

- [ ] **Step 1: scrivi le prove**

```python
def test_vince_il_semplice_se_lo_scarto_e_fortuna(): ...  # f1 0,60 e 0,62: "semplice"; 0,60 e 0,70 ma in un riquadro solo: "semplice"
def test_vince_il_complesso_se_lo_scarto_e_solido(): ...  # f1 0,60 e 0,70 in tutti i 20 riquadri: "unet-terreno"
def test_la_curva_prova_sempre_gli_stessi_riquadri(): ... # stessi id di prova per 0.25, 0.5, 0.75 e 1.0
def test_dino_senza_pesi_dice_come_averli(tmp_path): ...  # FileNotFoundError con il comando da eseguire
```

- [ ] **Step 2:** eseguile e controlla che falliscano.
- [ ] **Step 3:** implementa. Il confronto finale usa 3 semi per candidato.
- [ ] **Step 4:** esegui lo studio completo con la curva del vincitore.
- [ ] **Step 5:** scrivi in `HANDOFF.md` che cosa trova il vincitore, che cosa sbaglia e se altre lezioni aiuterebbero. Commit `Scelta del primo allievo`.

---

Finito il piano, il ciclo automatico della fase 3 avrà un piano suo, scritto con questi numeri in mano.
