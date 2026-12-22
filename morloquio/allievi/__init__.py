"""Interfaccia condivisa dai candidati."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from morloquio.esempi import Esempio


class Allievo(Protocol):
    nome: str

    def impara(self, esempi: Sequence[Esempio], seme: int) -> None: ...

    def guarda(self, esempio: Esempio) -> np.ndarray: ...
