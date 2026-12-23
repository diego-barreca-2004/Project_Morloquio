# Dati

L'elenco ufficiale, con licenza e uso permesso, è [`fonti.toml`](../fonti.toml). Una fonte nuova si aggiunge lì prima di toccarla. Sono ammessi solo dati, modelli e librerie con licenza aperta.

## Rilievo LiDAR

Piano straordinario di telerilevamento del Ministero dell'Ambiente, 1 m di dettaglio, CC BY 4.0. I voli nazionali sono del periodo 2008-2016. L'anno esatto di questa zona non è stato verificato.

Si scarica dal [visualizzatore del ministero](https://sim.mase.gov.it/pst/) senza registrarsi. Servono due prodotti, in due cartelle con questi nomi:

```
fogli/
  dtm_1x1/*.tif          il terreno nudo
  dsm_first_1x1/*.tif    la prima cosa che il raggio incontra: rami, tetti, terreno
```

Poi, in circa 20 secondi:

```sh
uv run morloquio prepara fogli
```

Il comando scrive `data/pronti/dtm.tif` e `data/pronti/dsm.tif`: 12 × 12 km, 1 m, UTM 33N. In questa zona 8 fogli per prodotto sono illeggibili e vengono saltati. Restano 1.168 riquadri coperti almeno al 99%.

Lo stesso visualizzatore usa un servizio che accetta fino a 20 fogli per richiesta:

1. l'elenco dei fogli sta in `https://gis.platform.sim.mase.gov.it/portalgis/rest/services/Hosted/Grigliato_lidar/FeatureServer/2/query`, campi `fid`, `tavola`, `regione`, `contratto`;
2. `POST https://sim.mase.gov.it/core/api/esri/api/v1/downloads` con `{"canale": "PST2", "prodotto": "LIDAR_2014", "layer": "dtm_1x1", "tileList": [...], "metadataList": []}` restituisce `idSessione`;
3. `GET .../downloads/{idSessione}` dice quando è pronto, `GET .../downloads/{idSessione}/file/{idFile}` scarica, `POST .../downloads/{idSessione}/ack` chiude.

## Foto aerea

Ortofoto AGEA 2024, 20 cm, CC BY 4.0 secondo le [note legali](https://geoportale.agea.gov.it/legal-notes).

- **Per la pagina delle lezioni** arriva da sola, a pezzi da circa 47 cm, e resta in `data/cache/`.
- **Per addestrare** si usano i GeoTIFF originali, perché la licenza nomina quelli. Si chiedono dal [geoportale](https://geoportale.agea.gov.it/): anno 2024, Calabria, i riquadri sulla zona, fino a 20 per richiesta. Servono un indirizzo e-mail e un controllo «non sono un robot», quindi lo fa una persona. Ogni foto pesa circa 1 GB. Vanno in `data/agea-2024/`.

Metti i file `.tif` o `.tiff` direttamente nella cartella. Ogni file deve identificare le bande rosso, verde e blu a 8 bit. Poi esegui

```sh
uv run morloquio prepara-foto data/agea-2024
```

Il comando legge le coordinate da ogni GeoTIFF e scrive `data/pronti/foto.tif` in UTM 33N sulla griglia di studio a mezzo metro. La quarta banda indica la copertura. Vale zero dove manca la foto, anche nei blocchi sigillati e nella fascia. I pixel originali a cavallo del sigillo restano fuori dalla lettura. Al confine può quindi mancare una striscia di foto. Se la preparazione fallisce resta il mosaico precedente.

Quando riceve il mosaico, `esempi.prepara` richiede la foto ovunque il LiDAR è valido, contorno compreso. Stima lo spostamento dai bordi della foto e del DSM. Se mancano dati o bordi, o se lo spostamento stimato supera 2 m, si ferma e indica il riquadro. Controlla la copertura, le coordinate e la posizione dei tetti rispetto al rilievo prima di riprovare. Le chiome e i cambiamenti fra i due voli possono alterare la stima.

Per ripetere le prove con GeoTIFF sintetici usa `uv run pytest -q tests/test_dati.py tests/test_esempi.py -k foto`. La tolleranza della prova di riproiezione è un pixel, quella sugli spostamenti è mezzo metro. Restano da verificare gli originali AGEA e da ispezionare a vista due riquadri di lezione.

## Lezioni

`privato/quaderno.sqlite3`, con 20 copie automatiche in `privato/copie/`. Non va su GitHub. La pagina le esporta in GeoJSON. Le tracce GPS caricate restano nel quaderno e non vengono esportate, perché raccontano dove è stata una persona.

Chi disegna sul sito scrive in un archivio privato su Vercel: ogni salvataggio è una versione nuova e restano le ultime 100. `uv run morloquio ritira` unisce quelle lezioni a questo quaderno. Un tratto tolto da una parte resta tolto, e le tracce GPS restano dove sono state caricate.

Le linee preparate da un agente stanno in una tabella a parte, `proposte`, e diventano tratti solo con la conferma di chi insegna. `uv run morloquio proponi` le manda sul sito da un file come questo, con i metri contati dall'angolo a sud ovest del riquadro:

```json
{"C4-37": [["sterrata", [[10, 20], [60, 25], [110, 20]]], ["fosso", [[10, 80], [110, 80]]]]}
```

Rimandare un riquadro sostituisce le linee ancora da controllare e non tocca quelle già decise.

## Prima misura: la cavità

Fatta il 22 dicembre 2026, per controllare l'idea di partenza prima di scrivere il piano. Il profilo del terreno lungo vie note è confrontato con quello di linee identiche spostate di 20-30 m. Il numero dice quante volte su 100 la via vera ha il segno più forte. A caso sarebbe 50. Fra parentesi l'intervallo al 95%.

| Segno | Sentieri, 6 m | Sentieri, 100 m | Piste, 6 m | Piste, 100 m | Ruscelli, 100 m |
|---|---|---|---|---|---|
| Cavità rispetto al pendio | 68 (56-83) | 84 (74-98) | 69 (66-72) | 80 (76-84) | 63 (53-71) |
| Cavità netta, con due sponde | 67 (64-80) | 76 (71-94) | 68 (64-71) | 70 (66-73) | **86 (82-90)** |
| Ripiano nel versante | 68 (56-80) | 76 (54-91) | 69 (66-73) | 72 (68-76) | 46 (40-52) |

Che cosa se ne ricava:

- la cavità funziona se è misurata rispetto al pendio e seguita per una cinquantina di metri o più;
- una cavità netta è più forte nei ruscelli che nei sentieri, 72 volte su 100: da sola porta fuori strada;
- il ripiano distingue i sentieri dai ruscelli, quindi i due segni vanno usati insieme;
- i sentieri noti misurati stanno in soli 6 posti: il numero solido è quello delle piste, che stanno in 106.

Per sapere dove guardare, questa misura ha usato OpenStreetMap, perché non c'era ancora nessuna lezione. Nessuna di quelle vie è diventata un esempio e la zona d'esame è rimasta fuori. Con le lezioni si rifà così:

```sh
uv run --group ricerca python ricerca/forma_vie.py lezioni.geojson
```
