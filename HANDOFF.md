# Handoff, 23 dicembre 2026

**Stato.** Confermati 30 riquadri, 25 a sorte e 5 scelti da un agente. Il ripasso alla cieca è disponibile sul computer e sul sito protetto. Del [piano del primo allievo](docs/superpowers/plans/2026-12-22-primo-allievo.md) sono pronti i Task da 1 a 5, il confronto LiDAR su tre semi, la curva della rete e la funzione `scegli`. Il Task 6 è provato con foto sintetiche. Mancano ancora le foto originali e i ripassi.

**Foto per lo studio.** Il comando `uv run morloquio prepara-foto data/agea-2024` prepara il mosaico. Le prove con dati finti coprono sistemi di coordinate diversi, sigilli, buchi e scostamento dal DSM. Istruzioni e limiti in [docs/DATI.md](docs/DATI.md). Restano da preparare gli originali e controllare a vista due riquadri di lezione.

**Task 7.** `studia` accetta `--candidati semplice,unet-terreno,unet-foto,unet-entrambi`. Basta una rete per riservare la scheda. Solo le ultime due richiedono `data/pronti/foto.tif`. Con `unet-foto` la rete vede solo la foto, ma lo studio usa ancora il LiDAR per verificare l'allineamento e valutare gli stessi pixel. La prova `uv run --no-sync pytest -q tests/test_unet.py -k prepara_gli_occhi` arriva alla pagella su CPU con esempi sintetici e reti ridotte. Per misurare l'effetto della foto servono gli originali.

**Task 8.** Anche `dino` richiede la foto. Usa i [pesi generici DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2#license) fissi sulla foto e addestra solo la testa che unisce i risultati al LiDAR. `uv run morloquio scarica-dino` controlla il file locale o lo scarica tramite il muro se manca. L'impronta in `fonti.toml` viene dal primo download ufficiale. Se il file cambia, il comando si ferma.

Con `CUDA_VISIBLE_DEVICES='' uv run --no-sync python ricerca/prova_dino.py` i pesi ufficiali su CPU danno probabilità identiche nelle due ripetizioni con foto sintetica. La somma per pixel si discosta da 1 al massimo di 0,00000018, entro la tolleranza di 0,00001. Per provare CUDA eseguire lo stesso script senza `CUDA_VISIBLE_DEVICES=''` nel turno della scheda. La prova `uv run --no-sync pytest -q tests/test_dino.py` arriva alla pagella con pesi e foto finti. Nessuna di queste verifiche misura quanti sentieri ritrova Dino.

**Per chi insegna.** Dal 23 dicembre alle 11:03, ora italiana, tutti i riquadri avranno almeno 24 ore. Ricaricare la pagina abituale, premere «Ripassa un riquadro», ridisegnare da zero e premere «Finisci il ripasso». Ripetere fino a completare due riquadri scelti e due a sorte. La pagina e `/stato` nascondono i disegni precedenti, le proposte e le tracce. Il secondo giro resta fuori dallo studio e dall'esportazione. La pagella riporta a parte l'accordo con i primi disegni suggeriti.

## Tre semi sul solo LiDAR, 23 dicembre

Sui 25 riquadri a sorte la rete guadagna **18,1 punti di F1** sul metodo semplice (al 95% da +9,2 a +26,5). Le proposte sono più precise, ma la rete perde circa due terzi delle vie disegnate. Tutti i disegni partono da suggerimenti. La percorribilità resta da verificare sul posto.

**Scelta provvisoria sul solo LiDAR.** `scegli` seleziona `unet-terreno`. Lo scarto supera i 3 punti richiesti e il limite inferiore è positivo. Quando ci saranno le foto, occorrerà ripetere il confronto completo. Ogni rete dovrà superare il candidato in testa sui medesimi riquadri sorteggiati.

| Candidato | Vie ritrovate (%) | Proposte giuste (%) | F1 medio (%) | F1 per seme 0, 1, 2 (%) |
|---|---:|---:|---:|---:|
| Semplice | 48,3 (36,2 a 63,0) | 10,0 (7,2 a 13,5) | 16,5 (12,3 a 21,5) | 16,3 / 17,3 / 16,0 |
| U-Net terreno | 34,0 (22,4 a 48,5) | 35,3 (25,5 a 44,7) | 34,6 (24,5 a 44,2) | 35,6 / 34,0 / 34,2 |

Ogni seme dà un voto sui metri totali. Le tabelle riportano la media dei tre voti. Per gli intervalli al 95% si ricampionano insieme gli stessi riquadri per ogni seme, candidato e quota. Gli intervalli valgono per questi semi e non tengono conto dell'influenza dei suggerimenti.

Sui sorteggiati la rete ritrova da 2.880 a 3.305 m su 8.892, il semplice da 4.188 a 4.415. Su tutti i riquadri la rete sbaglia soprattutto in aperto, con 5.092 a 7.151 m falsi e 6.767 a 7.386 m mancanti. Nel bosco i falsi vanno da 383 a 590 m. Sono minimi e massimi osservati nei tre studi. Il seme 0 ripete i voti per riquadro del giro precedente.

**Verifica interna delle soglie.** A lezioni complete, nella seconda divisione della rete i tre semi scelgono 0,1, 0,7 e 0,6. Ho provato a scegliere la soglia sulla media di due semi e a misurarla sul terzo, a rotazione, sempre sugli stessi disegni interni. Rispetto alla media delle due soglie applicate separatamente, la rete guadagna appena 0,4 punti di F1, da −1,2 a +2,2 nelle cinque divisioni. Questa verifica misura solo la stabilità tra semi. Le soglie delle pagelle restano quelle originali.

### Curva della rete

| Quota delle lezioni | F1 medio (%) | Scarto in punti dalla quota precedente |
|---|---:|---:|
| 25% | 20,5 (12,8 a 28,9) | |
| 50% | 30,9 (20,3 a 40,9) | +10,5 (+3,5 a +17,1) |
| 75% | 33,9 (22,1 a 45,2) | +2,9 (−0,04 a +5,55) |
| 100% | 34,6 (24,5 a 44,2) | +0,7 (−1,7 a +3,9) |

Il guadagno è chiaro dal primo quarto alla metà. Nei due passi successivi l'intervallo comprende lo zero. Con queste lezioni non sappiamo se aggiungerne altre aiuterebbe ancora. Gli scarti sono calcolati prima di arrotondare.

Per ogni seme, i riquadri di studio di una quota restano nella successiva. Le quote si arrotondano al riquadro più vicino, con almeno due riquadri per separare studio e verifica. Si azzerano anche i pesi e i bersagli dei riquadri omessi che ricadono nei contorni, con la fascia di 6 m dell'asfalto. La verifica interna viene rifatta a ogni quota. Le prove esterne restano fisse.

## Come ripetere la curva LiDAR

Codice `49f2e3e`. Dopo `uv run morloquio ritira`, eseguire un comando per turno della scheda. Usare un prefisso nuovo per una replica. Per ogni seme in `0 1 2` usare prima il 100% con entrambi i candidati, poi il 25, 50 e 75% con la sola rete. Esempio per il primo turno:

```sh
timeout -s INT -k 30s 19m uv run --no-sync morloquio studia --candidati semplice,unet-terreno --seme 0 --quota 1 --sessione curva-lidar-100-0
```

Il nome è `curva-lidar-PERCENTUALE-SEME`. Per le quote ridotte usare `--candidati unet-terreno` e `--quota 0.25`, `0.5` o `0.75`. Dopo un'interruzione ripetere lo stesso comando. La ripresa controlla versione, lezioni, mosaici, candidati, seme e quota.

Per leggere i risultati salvati e rifare la scelta con il codice attuale:

```sh
uv run --no-sync python - <<'PY'
import json
from pathlib import Path
from morloquio.studio import confronta, curva, scegli

pagelle = [
    json.loads(Path(f"runs/curva-lidar-{q}-{s}/pagella.json").read_text())
    for q in (100, 25, 50, 75) for s in range(3)
]
confronto = confronta(pagelle[:3])
print(json.dumps(confronto, indent=2))
print(scegli(confronto))
print(json.dumps(curva("unet-terreno", pagelle), indent=2))

from statistics import mean
for p in pagelle[:3]:
    for nome, c in p["candidati"].items():
        print(p["seme"], nome, c["sorteggiati"]["metri"], c["ambienti"])
        if p["seme"] == 0:
            for n in range(1, 6):
                def voti(cartella):
                    file = Path("runs") / cartella / nome / f"divisione-{n}.json"
                    return json.loads(file.read_text())["voti"]
                assert voti("notte-lidar-0") == voti("curva-lidar-100-0")

scarti = []
for divisioni in zip(*(p["candidati"]["unet-terreno"]["pieghe"] for p in pagelle[:3])):
    assert len({tuple(d["verifica"]) for d in divisioni}) == 1
    print([d["soglia"] for d in divisioni])
    f = [d["f1_interno"] for d in divisioni]
    giro = []
    for i, voto in enumerate(f):
        a, b = f[(i + 1) % 3], f[(i + 2) % 3]
        comune = max(voto, key=lambda s: a[s] + b[s])
        giro.append(voto[comune] - mean(voto[max(x, key=x.get)] for x in (a, b)))
    scarti.append(mean(giro))
print(mean(scarti), min(scarti), max(scarti))
PY
```

## Pagelle del 22 dicembre

**Tutte le lezioni di questo giro partono da proposte di un agente.** Chi insegna ha confermato 310 tratti su 310. Per tutti la percorribilità è «non so». Il voto misura l'accordo con i disegni. Per sapere dove si passa serve il controllo sul posto.

Su 25 riquadri a sorte, in percentuale. Tra parentesi gli intervalli al 95% ottenuti ricampionando interi riquadri. I margini non coprono l'effetto dei suggerimenti.

| Candidato | Vie ritrovate | Proposte giuste | F1 |
|---|---:|---:|---:|
| Semplice, soglie fino a 0,9 | 53,8 (43,8 a 66,0) | 9,1 (6,9 a 11,9) | 15,6 (12,0 a 19,7) |
| Semplice, soglie fino a 0,9999 | 47,1 (32,5 a 63,2) | 9,8 (7,1 a 13,3) | 16,3 (12,1 a 21,0) |
| U-Net, solo terreno | 37,2 (25,4 a 50,1) | 34,2 (23,9 a 42,8) | 35,6 (25,2 a 44,8) |

**Confronto LiDAR, seme 0.** Sulle stesse divisioni la rete guadagna 19,3 punti di F1 rispetto al semplice con soglie fino a 0,9999. L'intervallo al 95% va da +8,8 a +27,9 punti, ricampionando gli stessi riquadri per entrambi. Non comprende la variabilità tra semi. Il metodo semplice ripete la pagella delle 16:54.

La rete propone molto meno e perde anche vie disegnate. Sui sorteggiati ritrova 3.305 m su 8.892, contro 4.188 del semplice. Dei 9.855 m proposti dalla rete, 3.370 sono vicini ai disegni. Su tutti i riquadri restano 7.151 m falsi in aperto e 590 nel bosco. Sono conteggi di questi disegni.

**Soglie della rete.** Nelle prime tre verifiche interne ha vinto il minimo della griglia, 0,1. Ho ripetuto solo quelle verifiche aggiungendo 0,075, 0,05, 0,025 e 0,01. Tutte le soglie aggiunte peggiorano l'F1 in ciascuna delle tre divisioni. La griglia resta invariata. Per rifare questa verifica locale nel turno della scheda usare `uv run --no-sync python runs/notte-lidar-0/soglie.py`.

**Come ripetere il confronto.** Alla versione `d3ff6c6`, dopo `uv run morloquio ritira`, eseguire nel turno della scheda `timeout -s INT -k 30s 19m uv run --no-sync morloquio studia --candidati semplice,unet-terreno --sessione replica-lidar-0`. Se interrotto, ripetere il comando identico. Riparte dalla prima divisione incompleta. Per una nuova esecuzione cambiare nome. Per leggere l'originale usare `cat runs/notte-lidar-0/pagella.md`. Ogni cartella del candidato conserva anche i voti per riquadro.

**Soglie.** Stesso seme, stesse lezioni e stesse cinque divisioni, anche interne. Prima il massimo di 0,9 vinceva sempre. Ampliando la griglia, l'F1 nella verifica interna sale in tutte le divisioni. Vince 0,95 nella prima e 0,99 nelle altre quattro. Sui riquadri a sorte i metri proposti scendono da 63.236 a 51.197, quelli ritrovati da 4.785 a 4.188 su 8.892. Su tutti e 30 i riquadri i falsi restano soprattutto in aperto, da 65.330 a 53.100 m, contro 7.325 e 4.589 m nel bosco. Sono conteggi di questi disegni.

**Asfalto.** Il voto considera le vie naturali. Scarta le proposte classificate come asfalto e i metri di via naturale proposti entro 5 m da asfalto o tratti incerti disegnati. Questi metri non danno né punti né errori. È coerente con la misura scelta, ma può nascondere confusioni con l'asfalto. Oltre i 5 m, senza una via naturale vicina, la proposta conta come errore.

**Come rifare i conti.** Prima `uv run morloquio ritira`, poi `uv run morloquio studia --candidati semplice`. Per il primo voto il comando era lo stesso alla versione `a51bf3e`. Per leggere entrambi, `cat runs/2026-12-22-{1103,1654}/pagella.md`. I rispettivi `pagella.json` riportano le divisioni. Il secondo conserva anche l'F1 interno per ogni soglia. Per controllare le esclusioni, `uv run pytest -q tests/test_pagella.py`.

Per verificare le conferme e l'ora in cui anche l'ultimo riquadro diventa disponibile sul computer locale, dopo il ritiro eseguire

```sh
uv run python - <<'PY'
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from morloquio.quaderno import Quaderno

q = Quaderno(Path("privato/quaderno.sqlite3"))
print(Counter(q.completi().values()))
print(Counter((bool(t["proposta"]), t["percorribile"]) for t in q.tratti()))
ultimo = max(datetime.fromisoformat(t) for _, t in q._primo_giro().values())
print((ultimo + timedelta(hours=24)).astimezone())
PY
```

## Come provare il primo allievo

**Durata su CPU.** Con `CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR=/tmp/uv-morloquio-notte uv run --no-sync pytest -q --durations=10` le 319 prove sono passate in 56,74 e 54,85 secondi. Sono due misure sul portatile, la durata varia con il carico. Le prove condividono un solo mosaico sintetico. Per il comando `studia` e la prova di apprendimento della U-Net basta un versante più stretto.

I nuovi mosaici LiDAR omettono su disco i blocchi interamente privi di quote. Rasterio li legge come dati mancanti. Per verificare quote, maschera e blocchi su disco usare `uv run --no-sync pytest -q tests/test_dati.py -k mosaico`. I mosaici esistenti restano utilizzabili.

- **Dati finti.** `uv run pytest -q tests/test_pagella.py tests/test_esempi.py tests/test_vie.py tests/test_studio.py`. Le prove coprono riquadri vuoti, vie sul bordo, buchi nel LiDAR, incroci e ripetibilità della pagella. Per tutte le prove usa `uv run pytest -q`.
- **Lezioni vere.** `uv run morloquio studia --candidati semplice` richiede i mosaici in `data/pronti/` e almeno 10 riquadri finiti in almeno 5 blocchi nel quaderno locale. È il minimo tecnico del Task 5. Lo studio esclude i blocchi di prova e i riquadri adiacenti a quelli di prova, anche in diagonale. Maschera anche una fascia larga quanto il contorno lungo il confine dei blocchi esclusi. Le stesse regole valgono per la divisione interna usata per scegliere la soglia.
- **Risultati.** In `runs/AAAA-MM-GG-HHMM/`, leggi prima i riquadri sorteggiati di `pagella.md`. Gli intervalli al 95% derivano dal ricampionamento dei riquadri. `pagella.json` conserva anche le divisioni e le soglie. Entrambi riportano seme, versione del codice e impronta delle lezioni. Il voto misura l'accordo con i disegni. Per sapere dove si passa serve il controllo sul posto.

## Che cosa funziona, provato

- **Pagina delle lezioni.** Disegno con mouse e tastiera, scheda, riquadri scelti e a sorte, tracce GPX, bozza ritrovata dopo una chiusura, esportazione, zona d'esame chiusa, telefono, ingrandimento al 200%.
- **Sito delle lezioni.** La stessa pagina online, provata dal vivo: ingresso con il link personale, sei salvataggi insieme senza perdite, risposta persa e ripetuta senza doppioni, disegno con le dita, ritiro sul computer.
- **Proposte da confermare.** Un tocco conferma il riquadro e porta al successivo. Ogni linea si può correggere o togliere, le vie che mancano si disegnano. Finché non sono confermate non contano. Come si preparano: [AGENTS.md](AGENTS.md).
- **Dati.** La preparazione delle tessere LiDAR salta i riquadri sigillati. La pagina scarta le tessere della foto 2024 che toccano la zona d'esame, fascia inclusa. Al bordo può mancare una parte della foto.
- **Muro.** Il programma scarica solo dalle fonti della rete e apre i rivali solo a mappa congelata.
- **Esame.** Sorteggio, stima e verdetto, con intervalli controllati da 500 esami simulati a ogni giro di prove.
- **Misure.** La cavità rispetto al pendio funziona se seguita lungo la linea. Numeri in [docs/DATI.md](docs/DATI.md).

## Decisioni già prese

| Decisione | Perché |
|---|---|
| Si ricomincia da zero, senza riusare reti o esempi precedenti | Avevano imparato da OpenStreetMap, che ora è un rivale |
| Si insegnano riquadri interi, non singoli sentieri | La rete deve sapere anche dove non c'è niente |
| Metà dei riquadri a sorte | Chi insegna sceglierebbe solo i posti che conosce |
| Due occhi, LiDAR e foto 2024 | Il LiDAR vede sotto gli alberi ma è del 2008-2016. La foto dice com'è adesso |
| La zona d'esame ha una fascia di 250 m intorno | La rete guarda anche accanto al punto che giudica |
| 100 tratti sul posto, estratti a sorte dove le mappe non sono d'accordo | Con riquadri a sorte ne servirebbero molti di più, e due su tre sarebbero vuoti |
| Nel dubbio il punto va al rivale | Così una vittoria regge anche davanti a chi non ci crede |
| Un agente disegna, chi insegna conferma | Disegnare dal telefono è scomodo. Ogni linea ricorda se è nata da una proposta, così si misura quanto influenza |
| Il modello linguistico locale fa lavori ripetuti, non decide | Decidono chi insegna, Claude e i modelli di OpenAI, e i voti li danno regole fisse |

## Che cosa manca

Per Dino resta da verificare CUDA. I due tentativi del giro notturno sono terminati con uscita 75 prima di usare la scheda.

1. Raccogliere i quattro ripassi e misurare l'accordo. Aggiungere lezioni scelte da chi conosce i posti.
2. I GeoTIFF della foto 2024, da chiedere al geoportale (serve una persona, istruzioni in [docs/DATI.md](docs/DATI.md)). Servono per finire la verifica del Task 6.
3. Con gli originali, ritirare le lezioni e confrontare `semplice,unet-terreno,unet-foto,unet-entrambi,dino` su tre semi. Per la curva usare pagelle con gli stessi mosaici a ogni quota, perché l'impronta comprende anche la foto se presente.

## Trappole già incontrate

- `GoogleMapsCompatible` nell'indirizzo delle foto AGEA è il nome della griglia, non un servizio di Google.
- Il sito del ministero blocca i browser automatici. Un client HTTP semplice funziona.
- Una cavità netta con due sponde è quasi sempre acqua. Va usata quella rispetto al pendio.
- Il primo sorteggio dell'esame aveva preso un blocco a 420 m dal borgo. Ora vale la distanza minima di 1 km. Il sorteggio non si rifà.
- Su Vercel rasterio non parte, perché manca `libexpat`. Le conversioni di `zona` usano pyproj, con gli stessi risultati.
- La pagina vieta `eval`: nelle prove con Playwright si usa `expect`, non `wait_for_function`.
- `tests/test_pagina.py` si salta da sola se manca il browser: `uv run playwright install chromium`.

## Da confermare con chi insegna, prima dell'esame

- La definizione di «percorribile» in [PIANO.md](PIANO.md).
- Quante giornate sul posto sono possibili: 100 tratti ne chiedono circa sei.
