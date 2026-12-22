"""Il quaderno delle lezioni: tratti disegnati, riquadri finiti e tracce GPS di chi insegna.

Niente si cancella davvero: un tratto ritirato resta nel file con la data del ritiro.
Le linee proposte da un agente stanno a parte e diventano tratti solo se chi insegna le conferma.
"""

import hashlib
import itertools
import json
import math
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from morloquio import zona

VIE = ("sentiero", "sterrata", "asfalto")
INGANNI = ("fosso", "muretto", "altro")
TIPI = (*VIE, *INGANNI, "incerto")
FONTI = ("visto", "passato", "riferito")
PERCORRIBILE = ("si", "no", "non_so")
MODI = ("scelto", "sorteggiato")
CAMPI = ("tipo", "fonte", "quando", "percorribile", "nota", "punti")
METRI = (5, 5_000)
COPIE = 20


class Rifiuto(ValueError):
    """Il dato non si può salvare. Il messaggio è per chi disegna."""


def esigi(condizione: object, messaggio: str) -> None:
    if not condizione:
        raise Rifiuto(messaggio)


def adesso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _numero(valore: object) -> bool:
    return type(valore) in (int, float) and math.isfinite(valore)


def _controlla_linea(punti: object) -> float:
    """Lunghezza in metri di una linea valida, tutta dentro la zona delle lezioni."""
    esigi(isinstance(punti, list) and 2 <= len(punti) <= 2_000, "Servono da 2 a 2.000 punti.")
    esigi(
        all(isinstance(p, list) and len(p) == 2 and all(map(_numero, p)) for p in punti),
        "Coordinate non valide.",
    )
    esigi(all(abs(p[0]) <= 180 and abs(p[1]) < 85 for p in punti), "Coordinate non valide.")
    metri = zona.in_metri(punti)
    lunghezza = sum(math.dist(a, b) for a, b in itertools.pairwise(metri))
    esigi(METRI[0] <= lunghezza <= METRI[1], "Un tratto va da 5 metri a 5 chilometri.")
    for a, b in itertools.pairwise(metri):
        passi = max(1, math.ceil(math.dist(a, b) / 10))
        for i in range(passi + 1):
            t = i / passi
            controlla_posto(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    return lunghezza


def controlla_posto(est: float, nord: float) -> zona.Riquadro:
    dove = zona.riquadro_in(est, nord)
    esigi(dove, "Sei fuori dalla zona di lavoro.")
    esigi(not zona.sigillato(est, nord), "Questa zona è sigillata per l'esame.")
    return dove


def controlla(d: dict) -> float:
    esigi(
        isinstance(d.get("id"), str) and re.fullmatch("[0-9a-f]{32}", d["id"]), "Scheda non valida."
    )
    esigi(d.get("tipo") in TIPI, "Scegli che cos'è.")
    esigi(d.get("fonte") in FONTI, "Scegli come lo sai.")
    esigi(d.get("percorribile") in PERCORRIBILE, "Indica se ci si passa a piedi.")
    esigi(isinstance(d.get("nota"), str) and len(d["nota"]) <= 500, "La nota è troppo lunga.")
    if d["fonte"] == "passato":
        quando = str(d.get("quando"))
        esigi(re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", quando), "Indica mese e anno del passaggio.")
        esigi("1950-01" <= quando <= adesso()[:7], "La data del passaggio non è possibile.")
    else:
        esigi(d.get("quando") == "", "La data serve solo se ci sei passato.")
    if d["percorribile"] != "non_so":
        esigi(d["fonte"] != "visto", "Se lo vedi soltanto, non puoi sapere se ci si passa.")
        esigi(d["tipo"] in VIE, "Solo di una via si può dire se ci si passa.")
    return _controlla_linea(d.get("punti"))


def _controlla_riquadro(identificativo: object) -> None:
    try:
        dove = zona.riquadro(identificativo)
    except (TypeError, ValueError) as errore:
        raise Rifiuto("Riquadro sconosciuto.") from errore
    controlla_posto(dove.ovest, dove.sud)


def _da_proposta(identificativo: str, corpo: dict) -> dict:
    """Chi conferma guarda la mappa: non dice di esserci passato."""
    solo_vista = {"fonte": "visto", "quando": "", "percorribile": "non_so", "nota": ""}
    return {"id": identificativo} | solo_vista | corpo


def _controlla_dentro(identificativo: str, punti: list[list[float]]) -> None:
    """Chi conferma un riquadro guarda solo quello: una linea che esce passerebbe non vista."""
    dove = zona.riquadro(identificativo)
    for est, nord in zona.in_metri(punti):
        esigi(
            max(abs(est - dove.ovest - zona.LATO / 2), abs(nord - dove.sud - zona.LATO / 2))
            <= zona.LATO / 2 + 1,
            f"Una linea esce dal riquadro {identificativo}.",
        )


class Quaderno:
    def __init__(self, percorso: Path):
        self.percorso = Path(percorso)
        self.percorso.parent.mkdir(parents=True, exist_ok=True)
        with self._apri() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tratti(
                    id TEXT PRIMARY KEY, creato TEXT NOT NULL, ritirato TEXT,
                    metri REAL NOT NULL, corpo TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS riquadri(
                    quando TEXT NOT NULL, id TEXT NOT NULL, completo INTEGER NOT NULL,
                    modo TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS tracce(
                    id INTEGER PRIMARY KEY, caricata TEXT NOT NULL, nome TEXT NOT NULL,
                    inizio TEXT NOT NULL, corpo TEXT NOT NULL UNIQUE);
                CREATE TABLE IF NOT EXISTS proposte(
                    id TEXT PRIMARY KEY, riquadro TEXT NOT NULL, creata TEXT NOT NULL,
                    decisa TEXT, corpo TEXT NOT NULL);
            """)

    @contextmanager
    def _apri(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.percorso)) as db, db:
            yield db

    def salva(self, d: dict) -> None:
        metri = controlla(d)
        corpo = json.dumps({c: d[c] for c in CAMPI}, sort_keys=True, ensure_ascii=False)
        with self._apri() as db:
            db.execute(
                "INSERT OR IGNORE INTO tratti VALUES (?, ?, NULL, ?, ?)",
                (d["id"], adesso(), metri, corpo),
            )
            scritto = db.execute("SELECT corpo FROM tratti WHERE id = ?", (d["id"],)).fetchone()[0]
        esigi(scritto == corpo, "Questo tratto è già salvato con dati diversi. Ricarica la pagina.")

    def ritira(self, identificativo: str) -> None:
        with self._apri() as db:
            db.execute(
                "UPDATE tratti SET ritirato = ? WHERE id = ? AND ritirato IS NULL",
                (adesso(), identificativo),
            )

    def tratti(self) -> list[dict]:
        with self._apri() as db:
            righe = db.execute(
                """SELECT t.id, t.creato, t.metri, json_extract(p.corpo, '$.tipo'), t.corpo
                FROM tratti t LEFT JOIN proposte p ON p.id = t.id
                WHERE t.ritirato IS NULL ORDER BY t.rowid"""
            ).fetchall()
        return [
            {"id": i, "creato": c, "metri": m, "proposta": p} | json.loads(corpo)
            for i, c, m, p, corpo in righe
        ]

    def proponi(self, identificativo: str, linee: list[dict]) -> None:
        """Mette le linee al posto di quelle ancora da controllare nello stesso riquadro."""
        _controlla_riquadro(identificativo)
        esigi(identificativo not in self.completi(), "Questo riquadro è già finito.")
        esigi(isinstance(linee, list) and linee, "Non c'è nessuna linea.")
        nuove = []
        for linea in linee:
            esigi(isinstance(linea, dict), "Scheda non valida.")
            corpo = {"tipo": linea.get("tipo"), "punti": linea.get("punti")}
            controlla(_da_proposta("0" * 32, corpo))
            _controlla_dentro(identificativo, corpo["punti"])
            testo = json.dumps(corpo, sort_keys=True)
            nome = hashlib.sha256(f"{identificativo}{testo}".encode()).hexdigest()[:32]
            nuove.append((nome, identificativo, adesso(), testo))
        restano = ",".join("?" * len(nuove))
        with self._apri() as db:
            db.execute(
                f"""DELETE FROM proposte
                WHERE riquadro = ? AND decisa IS NULL AND id NOT IN ({restano})""",
                (identificativo, *(n[0] for n in nuove)),
            )
            db.executemany("INSERT OR IGNORE INTO proposte VALUES (?, ?, ?, NULL, ?)", nuove)

    def proposte(self) -> list[dict]:
        """Le linee che aspettano chi insegna, un riquadro dopo l'altro."""
        with self._apri() as db:
            righe = db.execute(
                "SELECT id, riquadro, corpo FROM proposte WHERE decisa IS NULL ORDER BY rowid"
            ).fetchall()
        return [{"id": i, "riquadro": r} | json.loads(corpo) for i, r, corpo in righe]

    def conferma(self, identificativo: str, tipi: dict[str, str | None]) -> None:
        """Che cos'è ogni linea proposta in un riquadro. `None` vuol dire che lì non c'è niente."""
        with self._apri() as db:
            righe = db.execute(
                "SELECT id, corpo, decisa FROM proposte WHERE riquadro = ? ORDER BY rowid",
                (identificativo,),
            ).fetchall()
        attese = {i for i, _, decisa in righe if decisa is None}
        esigi(
            isinstance(tipi, dict) and tipi and attese <= set(tipi) <= {i for i, *_ in righe},
            "Le linee da controllare sono cambiate. Ricarica la pagina.",
        )
        esigi(all(t is None or t in TIPI for t in tipi.values()), "Scegli che cos'è.")
        for i, corpo, _ in righe:
            if tipi.get(i):
                self.salva(_da_proposta(i, json.loads(corpo) | {"tipo": tipi[i]}))
        with self._apri() as db:
            db.executemany(
                "UPDATE proposte SET decisa = ? WHERE id = ? AND decisa IS NULL",
                [(adesso(), i) for i in tipi],
            )

    def completa(self, identificativo: str, completo: bool, modo: str) -> None:
        _controlla_riquadro(identificativo)
        esigi(isinstance(completo, bool) and modo in MODI, "Scheda non valida.")
        with self._apri() as db:
            db.execute(
                "INSERT INTO riquadri VALUES (?, ?, ?, ?)",
                (adesso(), identificativo, completo, modo),
            )

    def completi(self) -> dict[str, str]:
        """Riquadri finiti, con il modo in cui sono stati scelti."""
        with self._apri() as db:
            righe = db.execute(
                "SELECT id, completo, modo FROM riquadri ORDER BY quando, rowid"
            ).fetchall()
        ultimo = {identificativo: (completo, modo) for identificativo, completo, modo in righe}
        return {i: modo for i, (completo, modo) in ultimo.items() if completo}

    def aggiungi_traccia(self, nome: str, inizio: str, linee: list[list[list[float]]]) -> None:
        with self._apri() as db:
            db.execute(
                "INSERT OR IGNORE INTO tracce(caricata, nome, inizio, corpo) VALUES (?, ?, ?, ?)",
                (adesso(), nome, inizio, json.dumps(linee)),
            )

    def tracce(self) -> list[dict]:
        with self._apri() as db:
            righe = db.execute("SELECT id, nome, inizio, corpo FROM tracce ORDER BY id").fetchall()
        return [{"id": i, "nome": n, "inizio": s, "linee": json.loads(c)} for i, n, s, c in righe]

    def togli_traccia(self, identificativo: int) -> None:
        esigi(type(identificativo) is int, "Traccia sconosciuta.")
        with self._apri() as db:
            db.execute("DELETE FROM tracce WHERE id = ?", (identificativo,))

    def esporta(self) -> dict:
        """GeoJSON per l'addestramento. Le tracce GPS sono dati personali e restano fuori."""
        elementi = []
        for d in self.tratti():
            punti = d.pop("punti")
            elementi.append(
                {
                    "type": "Feature",
                    "id": d.pop("id"),
                    "geometry": {"type": "LineString", "coordinates": punti},
                    "properties": d,
                }
            )
        return {
            "type": "FeatureCollection",
            "features": elementi,
            "riquadri_completi": self.completi(),
        }

    def unisci(self, altro: Path) -> int:
        """Aggiunge disegni e riquadri di un altro quaderno e dice quante novità ha trovato.

        Un tratto ritirato da una parte resta ritirato. Le tracce GPS non si spostano, e neanche
        le proposte ancora da controllare.
        """
        with closing(sqlite3.connect(f"{Path(altro).absolute().as_uri()}?mode=ro", uri=True)) as db:
            tratti = db.execute("SELECT id, creato, ritirato, metri, corpo FROM tratti").fetchall()
            riquadri = db.execute("SELECT quando, id, completo, modo FROM riquadri").fetchall()
            decise = []
            if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'proposte'").fetchone():
                decise = db.execute(
                    """SELECT id, riquadro, creata, decisa, corpo FROM proposte
                    WHERE decisa IS NOT NULL ORDER BY rowid"""
                ).fetchall()
        for identificativo, *_, corpo in tratti:
            controlla({"id": identificativo} | json.loads(corpo))
        for identificativo, *_, corpo in decise:
            controlla(_da_proposta(identificativo, json.loads(corpo)))
        for _, identificativo, *_ in riquadri:
            _controlla_riquadro(identificativo)
        with self._apri() as db:
            db.executemany(
                """INSERT INTO tratti VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET ritirato = excluded.ritirato
                WHERE ritirato IS NULL AND excluded.ritirato IS NOT NULL""",
                tratti,
            )
            db.executemany(
                """INSERT INTO riquadri SELECT ?, ?, ?, ?
                WHERE NOT EXISTS (SELECT 1 FROM riquadri WHERE quando = ? AND id = ?)""",
                [(*r, *r[:2]) for r in riquadri],
            )
            db.executemany("INSERT OR IGNORE INTO proposte VALUES (?, ?, ?, ?, ?)", decise)
            return db.total_changes

    def copia(self) -> Path:
        """Copia di sicurezza accanto al quaderno. Restano le ultime 20."""
        cartella = self.percorso.parent / "copie"
        cartella.mkdir(exist_ok=True)
        destinazione = cartella / f"quaderno-{adesso().replace(':', '')}.sqlite3"
        with self._apri() as origine, closing(sqlite3.connect(destinazione)) as copia:
            origine.backup(copia)
        for vecchia in sorted(cartella.glob("quaderno-*.sqlite3"))[:-COPIE]:
            vecchia.unlink()
        return destinazione
