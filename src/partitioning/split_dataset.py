from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.preprocessing.transformations import DataLeakageError, TrainOnlyRobustScaler

PARTITIONS: tuple[str, str, str] = ("train", "val", "test")
DEFAULT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)


@dataclass(frozen=True)
class SplitConfig:
    ratios: tuple[float, float, float] = DEFAULT_RATIOS
    seed: int = 20260919
    stratify_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.ratios) != 3 or any(r <= 0 for r in self.ratios):
            raise ValueError("ratios debe tener tres valores positivos")
        if abs(sum(self.ratios) - 1.0) > 1e-9:
            raise ValueError("ratios debe sumar 1")


@dataclass
class SplitManifest:
    scheme: str
    seed: int
    ratios: tuple[float, float, float]
    partitions: dict[str, list[str]]
    subject_site: dict[str, str] = field(default_factory=dict)
    salt: str = ""

    def subjects(self, name: str) -> set[str]:
        return set(self.partitions[name])

    def assignment(self) -> dict[str, str]:
        return {s: p for p, ids in self.partitions.items() for s in ids}

    def counts(self) -> dict[str, int]:
        return {p: len(ids) for p, ids in self.partitions.items()}

    def sites(self, name: str) -> set[str]:
        return {
            self.subject_site[s]
            for s in self.partitions[name]
            if s in self.subject_site
        }


@dataclass(frozen=True)
class SplitCertificate:
    scheme: str
    counts: dict[str, int]
    pairwise_subject_intersections: dict[str, int]
    pairwise_hash_intersections: dict[str, int]
    manifest_sha256: str

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, sort_keys=True)


def _rank_key(subject_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{subject_id}".encode()).hexdigest()


def hash_subject(subject_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{subject_id}".encode()).hexdigest()


def _canonical_payload(m: SplitManifest) -> str:
    body = {
        "scheme": m.scheme,
        "seed": m.seed,
        "ratios": list(m.ratios),
        "partitions": {p: sorted(ids) for p, ids in sorted(m.partitions.items())},
        "subject_site": dict(sorted(m.subject_site.items())),
        "salt": m.salt,
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def seal_manifest(manifest: SplitManifest) -> str:
    return hashlib.sha256(_canonical_payload(manifest).encode()).hexdigest()


def verify_seal(manifest: SplitManifest, digest: str) -> None:
    if seal_manifest(manifest) != digest:
        raise DataLeakageError(
            "El manifiesto de partición fue modificado tras el sellado."
        )


def _allocate(
    n: int, targets_after: NDArray[np.float64], assigned: NDArray[np.int64]
) -> NDArray[np.int64]:
    desired = targets_after - assigned
    counts = np.floor(np.maximum(desired, 0.0)).astype(np.int64)
    while counts.sum() < n:
        counts[int(np.argmax(desired - counts))] += 1
    while counts.sum() > n:
        cand = np.where(counts > 0, counts - desired, -np.inf)
        counts[int(np.argmax(cand))] -= 1
    return counts


def _require_columns(subjects: pd.DataFrame, cols: Iterable[str]) -> None:
    missing = [c for c in cols if c not in subjects.columns]
    if missing:
        raise ValueError(f"Faltan columnas en la tabla de sujetos: {missing}")
    if subjects["subject_id"].duplicated().any():
        raise ValueError("subject_id debe ser único en la tabla de sujetos")


def patient_wise_split(
    subjects: pd.DataFrame, cfg: SplitConfig | None = None
) -> SplitManifest:
    c = cfg or SplitConfig()
    _require_columns(subjects, ("subject_id", *c.stratify_by))
    if len(subjects) < 3:
        raise ValueError("Se requieren al menos 3 sujetos para tres particiones")
    ratios = np.asarray(c.ratios, dtype=np.float64)
    parts: dict[str, list[str]] = {p: [] for p in PARTITIONS}

    if c.stratify_by:
        groups = list(subjects.groupby(list(c.stratify_by), sort=True, dropna=False))
    else:
        groups = [((), subjects)]
    assigned = np.zeros(3, dtype=np.int64)
    cum_n = 0
    for _, grp in groups:
        ids = sorted(grp["subject_id"].astype(str), key=lambda s: _rank_key(s, c.seed))
        cum_n += len(ids)
        counts = _allocate(len(ids), ratios * cum_n, assigned)
        start = 0
        for p, k in zip(PARTITIONS, counts, strict=True):
            parts[p].extend(ids[start : start + int(k)])
            start += int(k)
        assigned += counts

    site_map = _site_map(subjects)
    manifest = SplitManifest(
        "patient_wise", c.seed, c.ratios, parts, site_map, _salt(c.seed)
    )
    if any(len(v) == 0 for v in parts.values()):
        raise ValueError("Alguna partición quedó vacía; aumente el número de sujetos")
    return manifest


def _site_map(subjects: pd.DataFrame) -> dict[str, str]:
    if "site_id" not in subjects.columns:
        return {}
    return dict(
        zip(
            subjects["subject_id"].astype(str),
            subjects["site_id"].astype(str),
            strict=True,
        )
    )


def _salt(seed: int) -> str:
    return hashlib.sha256(f"aasim-phase2-salt:{seed}".encode()).hexdigest()[:32]


def site_wise_split(
    subjects: pd.DataFrame, cfg: SplitConfig | None = None
) -> SplitManifest:
    c = cfg or SplitConfig()
    _require_columns(subjects, ("subject_id", "site_id"))
    sites = subjects.groupby(subjects["site_id"].astype(str))["subject_id"].apply(
        lambda s: sorted(s.astype(str))
    )
    if len(sites) < 3:
        raise ValueError("La partición site-wise requiere al menos 3 centros")
    order = sorted(sites.index, key=lambda s: (-len(sites[s]), _rank_key(s, c.seed)))
    total = len(subjects)
    target = np.asarray(c.ratios) * total
    load = np.zeros(3)
    parts: dict[str, list[str]] = {p: [] for p in PARTITIONS}
    for i, site in enumerate(order):
        if i < 3:
            k = int(np.argsort(-target)[i])
        else:
            k = int(np.argmax(target - load))
        parts[PARTITIONS[k]].extend(sites[site])
        load[k] += len(sites[site])
    return SplitManifest(
        "site_wise", c.seed, c.ratios, parts, _site_map(subjects), _salt(c.seed)
    )


def leave_one_site_out(
    subjects: pd.DataFrame, cfg: SplitConfig | None = None
) -> Iterator[tuple[str, SplitManifest]]:
    c = cfg or SplitConfig()
    _require_columns(subjects, ("subject_id", "site_id"))
    for site in sorted(subjects["site_id"].astype(str).unique()):
        held = subjects[subjects["site_id"].astype(str) == site]
        rest = subjects[subjects["site_id"].astype(str) != site]
        if len(rest) < 2:
            raise ValueError("No quedan sujetos para entrenamiento/validación")
        r_tr = c.ratios[0] / (c.ratios[0] + c.ratios[1])
        ids = sorted(rest["subject_id"].astype(str), key=lambda s: _rank_key(s, c.seed))
        n_val = max(1, round((1 - r_tr) * len(ids)))
        parts = {
            "train": ids[n_val:],
            "val": ids[:n_val],
            "test": sorted(held["subject_id"].astype(str)),
        }
        yield (
            site,
            SplitManifest(
                f"leave_one_site_out[{site}]",
                c.seed,
                c.ratios,
                parts,
                _site_map(subjects),
                _salt(c.seed),
            ),
        )


@dataclass
class HierarchicalSplit:
    patient_wise: SplitManifest
    site_wise: SplitManifest | None
    multicenter: bool
    notes: list[str] = field(default_factory=list)


def hierarchical_split(
    subjects: pd.DataFrame, cfg: SplitConfig | None = None
) -> HierarchicalSplit:
    c = cfg or SplitConfig()
    pw = patient_wise_split(subjects, c)
    assert_disjoint_subjects(pw)
    notes: list[str] = []
    sw: SplitManifest | None = None
    multicenter = "site_id" in subjects.columns and subjects["site_id"].nunique() >= 3
    if multicenter:
        sw = site_wise_split(subjects, c)
        assert_disjoint_subjects(sw)
        assert_disjoint_sites(sw)
    else:
        notes.append(
            "Datos monocéntricos (< 3 centros): se omite la partición site-wise."
        )
    return HierarchicalSplit(pw, sw, multicenter, notes)


def assert_disjoint_subjects(manifest: SplitManifest) -> SplitCertificate:
    for name in PARTITIONS:
        ids = manifest.partitions.get(name, [])
        if not ids:
            raise DataLeakageError(f"La partición '{name}' está vacía.")
        if len(ids) != len(set(ids)):
            raise DataLeakageError(f"Sujetos duplicados dentro de '{name}'.")
    hashed = {
        p: {hash_subject(s, manifest.salt) for s in manifest.partitions[p]}
        for p in PARTITIONS
    }
    inter_ids: dict[str, int] = {}
    inter_hash: dict[str, int] = {}
    for a, b in combinations(PARTITIONS, 2):
        n_ids = len(manifest.subjects(a) & manifest.subjects(b))
        n_hash = len(hashed[a] & hashed[b])
        inter_ids[f"{a}&{b}"] = n_ids
        inter_hash[f"{a}&{b}"] = n_hash
        if n_ids or n_hash:
            raise DataLeakageError(
                f"Fuga de identidad: {n_ids} sujeto(s) compartido(s) entre {a} y {b}."
            )
    return SplitCertificate(
        scheme=manifest.scheme,
        counts=manifest.counts(),
        pairwise_subject_intersections=inter_ids,
        pairwise_hash_intersections=inter_hash,
        manifest_sha256=seal_manifest(manifest),
    )


def assert_disjoint_sites(manifest: SplitManifest) -> None:
    if not manifest.subject_site:
        raise DataLeakageError("El manifiesto no contiene información de centro.")
    for a, b in combinations(PARTITIONS, 2):
        shared = manifest.sites(a) & manifest.sites(b)
        if shared:
            raise DataLeakageError(
                f"Centros compartidos entre {a} y {b}: {sorted(shared)}"
            )


def make_window_grid(
    n_samples: int, fs: float, window_s: float, hop_s: float
) -> NDArray[np.int64]:
    win, hop = round(window_s * fs), round(hop_s * fs)
    if win <= 0 or hop <= 0:
        raise ValueError("window_s y hop_s deben ser positivos")
    starts = np.arange(0, n_samples - win + 1, hop, dtype=np.int64)
    return np.column_stack([starts, starts + win])


def assign_windows(windows: pd.DataFrame, manifest: SplitManifest) -> pd.DataFrame:
    if "subject_id" not in windows.columns:
        raise ValueError("La tabla de ventanas requiere 'subject_id'")
    mapping = manifest.assignment()
    unknown = sorted(set(windows["subject_id"].astype(str)) - set(mapping))
    if unknown:
        raise DataLeakageError(
            f"Sujetos sin asignación en el manifiesto: {unknown[:5]}"
        )
    out = windows.copy()
    out["partition"] = out["subject_id"].astype(str).map(mapping)
    assert_no_cross_partition_subjects(out)
    return out


def assert_no_cross_partition_subjects(windows_with_partition: pd.DataFrame) -> None:
    n_parts = windows_with_partition.groupby("subject_id")["partition"].nunique()
    bad = n_parts[n_parts > 1]
    if len(bad):
        raise DataLeakageError(f"Sujetos en varias particiones: {list(bad.index[:5])}")


def subject_group_kfold(
    train_subjects: Sequence[str], k: int, seed: int
) -> list[tuple[set[str], set[str]]]:
    if k < 2 or k > len(train_subjects):
        raise ValueError("k debe estar entre 2 y el número de sujetos")
    ordered = sorted(train_subjects, key=lambda s: _rank_key(s, seed))
    folds = [set(ordered[i::k]) for i in range(k)]
    return [(set(ordered) - f, f) for f in folds]


def fit_transform_partitions(
    features: pd.DataFrame,
    manifest: SplitManifest,
    feature_cols: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], TrainOnlyRobustScaler]:
    assert_disjoint_subjects(manifest)
    tab = assign_windows(features, manifest)
    train_rows = tab[tab["partition"] == "train"]
    scaler = TrainOnlyRobustScaler().fit(
        train_rows[list(feature_cols)],
        train_rows["subject_id"].astype(str).tolist(),
        manifest.subjects("train"),
    )
    out: dict[str, pd.DataFrame] = {}
    for name in PARTITIONS:
        rows = tab[tab["partition"] == name]
        scaled = scaler.transform(rows[list(feature_cols)])
        out[name] = pd.concat([rows[["subject_id"]], scaled], axis=1)
    assert_scaler_train_only(scaler, tab, manifest)
    return out, scaler


def assert_scaler_train_only(
    scaler: TrainOnlyRobustScaler,
    table_with_partition: pd.DataFrame,
    manifest: SplitManifest,
) -> None:
    train_ids = sorted(
        set(
            table_with_partition.loc[
                table_with_partition["partition"] == "train", "subject_id"
            ].astype(str)
        )
        & manifest.subjects("train")
    )
    digest = hashlib.sha256("|".join(train_ids).encode()).hexdigest()
    if digest != scaler.fitted_on_subjects_digest_:
        raise DataLeakageError(
            "La huella del escalador no coincide con los sujetos de entrenamiento."
        )
