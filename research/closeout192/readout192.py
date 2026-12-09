"""Separate the calibrated power mapping from its actual native response subspace."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from dynamics192 import BASE, METRICS, load_reference, paired_by_group, powers_from_reference, relative_power_metrics

HERE = Path(__file__).resolve().parent


def project_snapshot_power(reference, model, layout, volume, prescribed_load):
    """Fit the actual native response to reference log-power at the two scoring times."""
    basis = model.native_jacobian[layout, :, :reference.shape[-1]].numpy().T
    reference_shape = model.native_base_q[layout].numpy()
    load_terms = model.native_load_coefficients[layout, :, :reference.shape[-1]].numpy()
    delta = np.asarray(prescribed_load) - 1.
    offsets = np.column_stack((delta, delta ** 2)) @ load_terms
    # Core-mean normalizing leaves an unknown uniform additive offset in log-power.
    design = np.column_stack((basis, np.ones(len(basis))))
    log_targets = (np.log(reference / reference_shape) - offsets).T
    measure = np.sqrt(volume[:, None])
    coefficients = np.linalg.lstsq(design * measure, log_targets * measure, rcond=None)[0]
    raw = (basis @ coefficients[:-1]).T + offsets
    reconstruction = reference_shape * np.exp(raw.clip(-3., 3.))
    shape = reconstruction / reconstruction.mean(axis=-1, keepdims=True)
    return shape, basis.shape[1], int(np.count_nonzero(abs(raw) > 3.))


@torch.inference_mode()
def run():
    primary, reference_roster = BASE.roster()
    volume = BASE.physical_basis()[1].numpy()
    thickness = np.diff(BASE.geometry()[2])
    cases = {}
    with ZipFile(BASE.OBSERVATIONS) as observations, ZipFile(BASE.REFERENCES) as reference:
        BASE.collection(observations, "observations", primary, BASE.LOCK)
        BASE.collection(reference, "references", reference_roster, BASE.LOCK)
        for case, row in primary.items():
            raw, audit = BASE.member(observations, case, "observation")
            request = BASE.make_request(row, raw)
            layout = request["layout"]
            plan = BASE.LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
            clock = np.asarray(audit["future_time_h"], dtype=np.float64)
            power_hours = plan.starts[-1] + np.array([0., 24.])
            at = np.searchsorted(clock, power_hours)
            np.testing.assert_array_equal(clock[at], power_hours)
            ix, q = load_reference(reference, case, clock)
            q_ref = q[at]
            model = BASE.physical_model(layout)
            mapped = powers_from_reference(ix[at], power_hours, layout, plan)
            loads = [plan.endpoint(hour) for hour in power_hours]
            projected, n_modes, n_clipped = project_snapshot_power(q_ref, model, layout, volume, loads)
            outcomes = {
                "true_inventories_current_readout": relative_power_metrics(mapped, q_ref, thickness),
                "true_power_native_response_projection": relative_power_metrics(projected, q_ref, thickness),
            }
            cases[case] = dict(group=row["group"], layout=row["layout"],
                               number_of_response_coordinates=n_modes, clipped_cells=n_clipped,
                               prescribed_load=loads,
                               power_hours=power_hours.tolist(), methods=outcomes)
    names = ("true_inventories_current_readout", "true_power_native_response_projection")
    keys = [key for key in METRICS if key in next(iter(cases.values()))["methods"][names[0]]]
    medians = {name: {key: float(np.median([row["methods"][name][key] for row in cases.values()]))
                      for key in keys} for name in names}
    contrasts = {key: paired_by_group(cases, *names, key) for key in keys}
    return dict(cases=cases, medians=medians, projection_against_current=contrasts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "readout192.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Destination file already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = run()
    stamps = (BASE.OBSERVATIONS, BASE.REFERENCES, BASE.LOCK, Path(__file__), HERE / "dynamics192.py")
    BASE.write(args.out, dict(**result, source_checksums={file.name: BASE.digest(file) for file in stamps},
                              scope="Existing archived 184 prehistories. The projection uses reference power at both "
                                    "times and quantifies the actual native response subspace with matching load "
                                    "offsets and log-power clipping. "
                                    "It is neither a forecasting model nor a formal lower bound for change error."))


if __name__ == "__main__":
    main()
