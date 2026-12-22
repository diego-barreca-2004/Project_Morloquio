# Morloquio

Una rete neurale che impara che cos'è un sentiero visto dall'alto da una persona che glielo spiega, nella foto aerea e nel rilievo LiDAR. L'obiettivo è trovare più chilometri **percorribili a piedi** di OpenStreetMap, Google Maps, Strava, Wikiloc e Komoot, e dimostrarlo controllando sul posto.

**A che punto siamo:** fase 1 di 6. Il tavolo per disegnare le lezioni funziona. Nessuna rete è ancora stata addestrata e nessun risultato è stato misurato.

## Come lavora

1. Una persona disegna tutte le vie di un riquadro di 250 metri, e anche ciò che inganna: fossi, muretti, terrazze. Se un agente ha già preparato le linee, la persona le corregge e le conferma.
2. La rete impara da quei riquadri e prova su altri che non ha mai visto.
3. La rete propone i posti in cui è più incerta, la persona corregge, la rete ristudia.
4. A lavoro finito la mappa si congela. Solo allora si aprono le mappe rivali e si va a controllare un campione di tratti estratto a sorte, in una zona rimasta sigillata dal primo giorno.

Le mappe rivali non insegnano mai niente alla rete: danno solo il voto alla fine. Lo fa rispettare il codice, in [`morloquio/muro.py`](morloquio/muro.py).

## Provarlo

Servono [uv](https://docs.astral.sh/uv/) e i dati LiDAR, che si preparano come spiegato in [docs/DATI.md](docs/DATI.md).

```sh
uv run morloquio lezioni
```

Si apre una pagina sul tuo computer. Le lezioni restano in `privato/`, fuori da questa repo.

Per disegnare anche dal telefono la stessa pagina si pubblica su Vercel: `uv run morloquio sito` prepara la cartella e stampa il comando. Servono un archivio Blob privato e una chiave in `CHIAVE_LEZIONI`. Il link personale è `https://il-tuo-sito/#chiave=...` e va scritto in `privato/sito.txt`. `uv run morloquio ritira` riporta le lezioni sul computer.

## Dove leggere il resto

- [PIANO.md](PIANO.md): la domanda di ricerca, le fasi e quando si passa alla successiva
- [docs/PROTOCOLLO.md](docs/PROTOCOLLO.md): le regole dell'esame, scritte prima di avere risultati
- [docs/DATI.md](docs/DATI.md): da dove vengono i dati e che cosa abbiamo già misurato
- [HANDOFF.md](HANDOFF.md): stato del lavoro e prossimo passo

## Licenze

Il codice è [Apache-2.0](LICENSE). Rilievo LiDAR: Ministero dell'Ambiente e della Sicurezza Energetica, Piano straordinario di telerilevamento, CC BY 4.0. Ortofoto: AGEA, CC BY 4.0. La mappa della pagina usa [Leaflet](web/leaflet/LICENSE), BSD-2-Clause. L'elenco completo delle fonti, con l'uso permesso per ognuna, è in [`fonti.toml`](fonti.toml).
