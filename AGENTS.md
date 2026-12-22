# Istruzioni per gli agenti

Rispondi sempre in italiano semplice, con gli accenti giusti e senza trattini lunghi. Prima di lavorare leggi [HANDOFF.md](HANDOFF.md) e [PIANO.md](PIANO.md). Se esiste, leggi anche `privato/locale.md`: descrive questo computer e non va su GitHub.

## L'obiettivo

Più chilometri percorribili a piedi dei rivali, dimostrati sul posto. Non più linee: più linee percorribili. Se una scelta aumenta le linee ma non i chilometri percorribili, è sbagliata.

## Regole che non si discutono

1. **Il muro.** Le mappe di OpenStreetMap, Meta, Microsoft, Google, Strava, Wikiloc e Komoot non entrano mai in addestramento, scelta degli esempi, soglie, scelta del modello o mappa. Neanche per «dare un'occhiata». I rivali aperti si leggono solo con `muro.rivale`, a mappa congelata. Quelli chiusi li guarda solo una persona: nessun agente apre quelle mappe, le scarica o le fotografa. Il divieto riguarda le mappe, non gli strumenti aperti delle stesse aziende, come PyTorch o DINOv2.
2. **La zona d'esame è sigillata.** Niente disegni, previsioni, statistiche o immagini di quei blocchi prima dell'esame. `zona.sigillato` dice dove. Non si cambiano seme, blocchi o fascia.
3. **Solo licenze aperte** per dati, modelli e librerie. Una fonte nuova si aggiunge prima in `fonti.toml`, con il link che prova la licenza. Pesi con clausole non commerciali: no. Niente servizi a pagamento. I driver e i pacchetti `nvidia-*` che PyTorch porta con sé si considerano parte del sistema.
4. **I voti vengono solo da posti mai visti.** Si prova sempre su blocchi esclusi dallo studio. Soglie e scelte si decidono dentro lo studio, mai guardando il voto finale.
5. **Niente numeri senza prova.** Ogni numero scritto nei documenti ha un comando che lo rifà e un margine d'errore. Un risultato brutto si scrive uguale.
6. **I disegni sono insostituibili.** `privato/quaderno.sqlite3` e l'archivio del sito non si cancellano, non si ricreano e non si modificano a mano. Un cambio di formato aggiunge campi e legge anche i vecchi. Prima si fa una copia con `Quaderno.copia`.
7. **Chi decide.** Decidono chi insegna, Claude e i modelli di OpenAI. Il modello locale Qwen serve solo per lavori ripetuti, come raggruppare, riscrivere o ricontrollare un elenco: non sceglie, non dà voti e non conferma niente. Voti e soglie li danno regole fisse.

## Comandi

```sh
uv sync --all-groups                         # prepara tutto
uv run morloquio lezioni                     # apre il tavolo delle lezioni su questo computer
uv run morloquio ritira                      # porta qui le lezioni disegnate sul sito
uv run morloquio proponi <file.json>         # manda sul sito linee da far confermare
uv run morloquio sito                        # prepara il sito delle lezioni in data/sito
uv run morloquio prepara <cartella>          # costruisce i mosaici LiDAR
uv run pytest -q                             # tutte le prove
uv run ruff check . && uv run ruff format .  # forma del codice
```

Prima di dire che qualcosa funziona, esegui prove e controllo della forma. Se tocchi la pagina, guardala anche in un browser.

## Mappa del codice

| File | Che cosa fa |
|---|---|
| `morloquio/zona.py` | griglia dei riquadri, blocchi d'esame, fascia sigillata |
| `morloquio/dati.py` | mosaici LiDAR e copertura |
| `morloquio/muro.py` | unica porta verso internet, congelamento, accesso ai rivali |
| `morloquio/quaderno.py` | lezioni: tratti, riquadri finiti, tracce |
| `web/` | la pagina in cui si disegna, uguale sul computer e sul sito |
| `morloquio/sportello.py` | le risposte alla pagina, uguali sul computer e sul sito |
| `morloquio/lezioni.py` | il tavolo sul computer |
| `morloquio/nuvola.py`, `sito/` | il tavolo sul sito: quaderno a versioni, link personale, Vercel |
| `morloquio/sito.py` | prepara il sito e riporta qui le lezioni |
| `morloquio/tessere.py` | rilievo e foto da mostrare nella pagina |
| `morloquio/esame.py` | sorteggio e conti dell'esame |
| `ricerca/` | misure che si possono rifare e tavole per preparare le proposte, fuori dal programma |

## Codice

- Nomi, commenti e messaggi in italiano, comandi e librerie con il loro nome. Python 3.12, righe da 100 caratteri.
- La soluzione più piccola che regge. Niente classi, opzioni o livelli per bisogni futuri. Prima di scrivere cerca se esiste già qui, nella libreria standard o in una dipendenza presente.
- Un commento dice il perché, non il che cosa.
- Ogni regola che conta ha una prova che fallisce se la togli.

## Sito delle lezioni

- Chi insegna disegna di solito sul sito. Prima di studiare o contare le lezioni esegui `uv run morloquio ritira`: si può ripetere quando si vuole e non toglie niente.
- `privato/sito.txt` contiene il link personale, che è una password: non si stampa, non si copia nei documenti e non va su GitHub.
- `zona`, `quaderno`, `gpx`, `sportello` e `nuvola` girano anche online: niente rasterio, numpy, scipy o Pillow in quei file. Una prova lo controlla.
- Se cambia la pagina o uno di quei file, il sito va rifatto con `uv run morloquio sito` e poi con il comando che stampa.

## Proposte

Disegnare dal telefono è scomodo, quindi le linee le prepara Claude o Codex e chi insegna le conferma.

- Si guardano solo la foto AGEA e il LiDAR, mai una mappa. `uv run python ricerca/tavola.py <file.json> <riquadro>` mostra i due occhi con la griglia in metri e le linee sopra. Si ritocca finché cadono sulla via: l'addestramento perdona 5 metri.
- Si propongono riquadri interi, nell'ordine del sorteggio, con vie e inganni. Se non si capisce che cos'è una linea, il tipo è `incerto`: decide chi insegna.
- Una proposta non è una lezione. Non entra in `tratti()`, nell'esportazione o in un voto finché chi insegna non conferma il riquadro. Nessun agente conferma al suo posto, nemmeno per prova.
- Dopo la conferma il campo `proposta` dice il tipo suggerito, ed è vuoto se la linea l'ha disegnata una persona. Le proposte scartate restano nel quaderno.
- I file delle proposte stanno in `privato/proposte/`.

## Pagina

Direzione provvisoria: nessuno ha ancora dato uno stile, quindi è una bozza calma (energia 1, ritmo 1, movimento 1). La mappa occupa tutto, un solo pannello color carta, un solo arancione per l'azione principale e per le vie, azzurro per gli inganni, titolo in corsivo come sui fogli delle vecchie carte topografiche. Contrasto almeno 4,5 a 1, tutto usabile da tastiera, comandi alti almeno 44 px, ogni errore dice che cosa fare.

## Git

Si lavora sul ramo `ricerca`. Commit piccoli, in italiano, senza righe di attribuzione a strumenti o agenti. Push quando le prove passano. Mai force-push, mai riscrivere la storia. `data/`, `runs/` e `privato/` restano fuori.

Le istruzioni del progetto stanno solo in questo file: non creare `CLAUDE.md`, `GEMINI.md` o `AGENTS.override.md`.
