"""Load the generated dataset and select cases and scored branches.

A case is one contingency in one load scenario. A branch is scored in a case when its AC power flow
converged, the branch has a rating (not an impedance element) and it is still in service.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gridgnn.generate import SET_NAMES, TEST_A, TEST_B, TEST_C, TRAIN, VAL, VAL_SEEN  # noqa: F401
from gridgnn.grid import IMPEDANCE

DEFAULT_FILE = Path(__file__).resolve().parents[2] / "data" / "gen" / "case118_s300_seed0.npz"
EVAL_SETS = {"val": VAL, "val_seen": VAL_SEEN, "test_A": TEST_A, "test_B": TEST_B, "test_C": TEST_C}


@dataclass
class Dataset:
    a: dict

    @classmethod
    def load(cls, path: Path | str = DEFAULT_FILE) -> "Dataset":
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    def __getitem__(self, k):
        return self.a[k]

    @property
    def n_bus(self) -> int:
        return len(self.a["bus_kv"])

    @property
    def n_branch(self) -> int:
        return len(self.a["br_from"])

    def cases(self, set_id: int) -> np.ndarray:
        """Converged cases in a set, in file order."""
        return np.flatnonzero((self.a["case_set"] == set_id) & self.a["converged"])

    def outages(self, c: np.ndarray | int) -> list[tuple[int, ...]]:
        o1, o2 = np.atleast_1d(self.a["case_out1"][c]), np.atleast_1d(self.a["case_out2"][c])
        return [(int(a),) if b < 0 else (int(a), int(b)) for a, b in zip(o1, o2)]

    def scored(self, c: np.ndarray) -> np.ndarray:
        """[cases, branches] bool: which branches are scored in each case."""
        return ~np.isnan(self.a["post_loading"][c]) & (self.a["br_kind"] != IMPEDANCE)[None, :]

    def pre_loading(self, c: np.ndarray) -> np.ndarray:
        """[cases, branches] pre-contingency loading of each case's scenario."""
        return self.a["pre_loading"][self.a["case_scenario"][c]]
