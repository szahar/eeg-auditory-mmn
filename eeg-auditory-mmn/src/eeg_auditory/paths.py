"""Output file names shared by the pipeline scripts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SubjectPaths:
    """All files written for one subject, under ``<out_dir>/sub-XX/``.

    Names follow MNE conventions (``_raw.fif``, ``-epo.fif``, ``-ave.fif``,
    ``_ica.fif``) so MNE does not warn when reading them.
    """

    out_dir: Path
    subject: int

    @property
    def root(self) -> Path:
        return Path(self.out_dir) / f"sub-{self.subject:02d}"

    def _f(self, suffix: str) -> Path:
        return self.root / f"sub-{self.subject:02d}_{suffix}"

    # 01_preprocess.py
    @property
    def preproc_raw(self) -> Path:
        return self._f("preproc_raw.fif")

    @property
    def qc_epochs(self) -> Path:
        return self._f("qc-epo.fif")

    @property
    def blocks(self) -> Path:
        return self._f("blocks.json")

    # 02_clean.py
    @property
    def bad_channels(self) -> Path:
        return self._f("bad_channels.json")

    @property
    def ica(self) -> Path:
        return self._f("ica.fif")

    @property
    def ic_labels(self) -> Path:
        return self._f("ic_labels.csv")

    @property
    def cleaned_raw(self) -> Path:
        return self._f("cleaned_raw.fif")

    @property
    def auto_epochs(self) -> Path:
        return self._f("auto-epo.fif")

    @property
    def cleaned_epochs(self) -> Path:
        return self._f("cleaned-epo.fif")

    @property
    def rejection(self) -> Path:
        return self._f("rejection.json")

    # 03_erp_mmn.py
    def condition_evokeds(self, condition: str) -> Path:
        """standard, deviant, standard_bal, deviant_bal and mmn of one condition."""
        return self._f(f"{condition}-ave.fif")

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    def mkdirs(self) -> SubjectPaths:
        self.figures.mkdir(parents=True, exist_ok=True)
        return self


def _json_default(obj):
    if hasattr(obj, "tolist"):        # numpy arrays and scalars
        return obj.tolist()
    return str(obj)


def write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, default=_json_default))


def read_json(path: Path):
    return json.loads(Path(path).read_text())
