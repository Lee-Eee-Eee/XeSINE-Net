"""Read only audited non-test trajectories from the frozen long-window split."""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "modular163"))
from rate163 import load_cases as load_development

ROLES = {"train_development": 44, "validation": 12}


@dataclass
class Case:
    layout: int
    group: str
    time_h: np.ndarray
    fields: dict
    source: dict
    rated_start_h: float
    row: dict

    def rated_slice(self):
        start = int(np.searchsorted(self.time_h, self.rated_start_h))
        if start >= len(self.time_h) or self.time_h[start] != self.rated_start_h:
            raise ValueError(f"Missing +{self.rated_start_h:g} h rated handover for {self.group}")
        if "power_mw" in self.fields:
            np.testing.assert_allclose(self.fields["power_mw"][start:], 2750., atol=1e-8, rtol=0)
        return slice(start, None)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def frozen_rows(role):
    if role not in ROLES:
        raise ValueError(f"Unsupported role: {role}")
    rows = {}
    prior_hash = None
    for stage in (161, 162):
        lock = RESEARCH / f"xenon_split{stage}/xenon_split{stage}.json"
        spec = json.loads(lock.read_bytes())
        locked_hash = digest(lock)
        if stage == 162 and spec["prior_split_sha256"] != prior_hash:
            raise ValueError("The expanded split differs from the frozen stage 161 split")
        prior_hash = locked_hash
        for row in spec["cases"]:
            if row["role"] == role:
                case = row["case"]
                if case in rows:
                    raise ValueError(f"Duplicate split row: {case}")
                rows[case] = dict(row, stage=stage, lock_sha256=locked_hash)
    if len(rows) != ROLES[role] or len({r["group"] for r in rows.values()}) != len(rows):
        raise ValueError(f"Unexpected case or group count for {role}")
    return rows


def load_received(case, row, received, full):
    directory = received / case
    path = directory / "trajectory.npz"
    audit_path = directory / "audit.json"
    audit = json.loads(audit_path.read_bytes())
    layout = int(row["layout"][-1])
    expected = dict(status="passed", role=row["role"], group=row["group"], layout=layout,
                    stage=row["stage"], locked_split_sha256=row["lock_sha256"],
                    trajectory_sha256=digest(path))
    if any(audit.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Audit does not match frozen split and payload: {case}")
    with np.load(path, allow_pickle=False) as data:
        clock = data["time_h"]
        if clock[-1] != 72. or not np.any(clock == 0.) or not np.all(np.diff(clock) > 0.):
            raise ValueError(f"Invalid native clock: {case}")
        cutoff = max(12., float(row["last_load_change_h_after_issue"]))
        rated_start = clock[np.searchsorted(clock, cutoff)]
        start = 0 if full else np.searchsorted(clock, rated_start)
        fields = {key: torch.from_numpy(data[key][start:].copy()) for key in ("ix", "source", "capture")}
        fields["power_mw"] = torch.from_numpy(data["power_mw"][start:].copy())
        if full:
            for key in ("power", "lam"):
                fields[key] = torch.from_numpy(data[key].copy())
            fields["q"] = fields["power"] / fields["power"].mean(-1, keepdim=True)
    source = dict(audit, audit_sha256=digest(audit_path))
    record = Case(layout, row["group"], clock[start:], fields, source, float(rated_start), row)
    record.rated_slice()
    return record


def load_cases(role, received=HERE / "received", include=None, full=False):
    rows = frozen_rows(role)
    wanted = set(rows) if include is None else set(include)
    if not wanted <= rows.keys() or not wanted:
        raise ValueError(f"Requested case outside {role}")
    original = load_development() if wanted & {case for case, r in rows.items()
                                                if r.get("already_examined_at_72h")} else {}
    result = {}
    for case in sorted(wanted):
        row = rows[case]
        if case in original:
            old = original[case]
            result[case] = Case(old.layout, row["group"], old.time_h, old.fields,
                                old.source, float(old.time_h[0]), row)
        else:
            result[case] = load_received(case, row, received, full)
    return result
