"""Frozen-gain conceptual PI suppression check for course topic 19.

Effective upper-core absorption, not calibrated physical rod/boron control.
Two runs start from the same nonzero-absorption equilibrium and receive the
same 14-hour prescribed disturbance. Afterwards, open-loop returns to r0;
PI uses a nonzero equilibrium AO reference, bounded absorption, causal sampled
measurements, conditional-integration anti-windup and linear command ramps.
No learned controller or gain search is used.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from xenon_axial_feedback import AxialFeedback, Parameters

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/route1_control_check_v1"
R0, RMIN, RMAX = 0.006, 0.0, 0.016
KP, KI = 0.03, 0.0005  # absorption/AO_fraction; absorption/(AO_fraction*hour)
ENABLE, SAMPLE, STOP = 14.0, 0.5, 72.0


class Disturbance:
    knots = np.array([0, 2, 3, 6, 7, 8, 10, 12, 14], float)
    powers = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.05, 1.05, 1.5])
    rods = np.array([R0, R0, 0.009, 0.009, R0, R0, R0, R0, R0])

    def __call__(self, t):
        return float(np.interp(t, self.knots, self.powers)), float(np.interp(t, self.knots, self.rods))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(mode, parameters, initial, reference):
    model = AxialFeedback(parameters)
    times = np.arange(0, STOP + SAMPLE / 2, SAMPLE)
    disturbance = Disturbance()
    state = initial.copy()
    states, fields, values, rods, errors, saturation = [], [], [], [], [], []
    integral = 0.0
    rod_now = R0
    target_commands = []
    for j, t in enumerate(times):
        if t <= ENABLE:
            power, rod_now = disturbance(t)
        else:
            power = 1.5
        phi, k = model.solve_flux(state, power, rod_now)
        error = float(model.axial_offset(phi) - reference)
        states.append(state.copy()); fields.append(phi); values.append(k)
        rods.append(rod_now); errors.append(error)
        if j == len(times) - 1:
            saturation.append(False)
            break
        tnext = times[j + 1]
        if t < ENABLE:
            plan = disturbance
            next_rod = disturbance(tnext)[1]
            clipped = False
        else:
            if mode == "pi":
                proposed_integral = integral + error * SAMPLE
                raw = R0 + KP * error + KI * proposed_integral
                # Fixed standard anti-windup rule: do not accumulate an error
                # whose sign pushes an already saturated actuator further out.
                pushes_saturation = ((raw > RMAX and error > 0)
                                      or (raw < RMIN and error < 0))
                if not pushes_saturation:
                    integral = proposed_integral
                raw = R0 + KP * error + KI * integral
                next_rod = float(np.clip(raw, RMIN, RMAX))
                clipped = bool(raw < RMIN or raw > RMAX)
            else:
                next_rod, clipped = R0, False
            start_rod = rod_now
            # The command computed at t is reached at t+0.5h; no future error
            # is used. A ramp avoids unmodelled instantaneous rod jumps.
            def plan(at, left=t, right=tnext, start=start_rod, end=next_rod):
                return 1.5, start + (end - start) * np.clip((at - left) / (right - left), 0, 1)
        saturation.append(clipped)
        target_commands.append(next_rod)
        record = model.integrate(state, [t, tnext], plan, max_step=0.1)
        state = record["state"][-1]
        rod_now = next_rod
    return dict(time_h=times, state=np.array(states), phi=np.array(fields),
                k=np.array(values), rod=np.array(rods), error_AO=np.array(errors),
                command_saturated=np.array(saturation), target_commands=np.array(target_commands),
                statistics=model.statistics())


def metrics(record, reference):
    time = record["time_h"]
    error = record["error_AO"]
    active = time >= ENABLE
    result = {}
    for label, lo, hi in [("after_control", ENABLE, STOP), ("late_24_72h", 24, 72), ("late_48_72h", 48, 72)]:
        e = error[(time >= lo) & (time <= hi)]
        result[label] = dict(
            rms_AO_excursion_pp=float(100 * np.sqrt(np.mean(e**2))),
            max_abs_AO_excursion_pp=float(100 * np.max(abs(e))),
            peak_to_peak_AO_pp=float(100 * np.ptp(e)),
        )
    result.update(
        reference_AO_percent=100 * reference,
        saturation_fraction=float(np.mean(record["command_saturated"][active][:-1])),
        cumulative_absorption_action=float(np.sum(abs(np.diff(record["rod"][active])))),
        absorption_min=float(np.min(record["rod"][active])),
        absorption_max=float(np.max(record["rod"][active])),
        integral_abs_absorption_deviation_h=float(np.trapezoid(abs(record["rod"][active] - R0), time[active])),
    )
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    parameters = Parameters()
    model = AxialFeedback(parameters)
    initial = model.equilibrium(1.5, R0)
    initial_phi, _ = model.solve_flux(initial, 1.5, R0)
    reference = float(model.axial_offset(initial_phi))
    # Verify feedback sign before simulation; never tune gains on outcomes.
    minus = model.axial_offset(model.solve_flux(initial, 1.5, R0 - 1e-5)[0])
    plus = model.axial_offset(model.solve_flux(initial, 1.5, R0 + 1e-5)[0])
    slope = float((plus - minus) / 2e-5)
    if slope >= 0:
        raise RuntimeError("Positive Kp would have the wrong feedback sign")
    records = {mode: run(mode, parameters, initial, reference) for mode in ["open", "pi"]}
    results = {mode: metrics(record, reference) for mode, record in records.items()}
    prefix_match = float(np.max(abs(records["open"]["state"][:29] - records["pi"]["state"][:29])))
    for mode, record in records.items():
        np.savez_compressed(OUT / (mode + ".npz"), **{k:v for k,v in record.items() if k != "statistics"})
    summary = dict(
        version="conceptual_pi_v1",
        source="https://doi.org/10.1051/epjn/2020009",
        parameters=asdict(parameters),
        control=dict(kp=KP, ki_per_h=KI, sample_h=SAMPLE, ramp_h=SAMPLE,
                     active_from_h=ENABLE, r0=R0, bounds=[RMIN, RMAX],
                     reference="AO of the initial equilibrium at power1.5/absorption r0, not zero",
                     anti_windup="conditional integration; skip error pushing saturation further",
                     tuning="fixed before runs; no gain search"),
        disturbance=dict(time_h=Disturbance.knots.tolist(),power=Disturbance.powers.tolist(),rod=Disturbance.rods.tolist()),
        instantaneous_dAO_dabsorption=slope,
        identical_precontrol_state_max_difference=prefix_match,
        results=results,
        solver_statistics={mode:r["statistics"] for mode,r in records.items()},
        runtime_s=perf_counter()-started,
        scope="Effective one-group conceptual suppression check; not plant-calibrated controller, rod worth, speed or safety assessment",
    )
    (OUT / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,dpi=160)
    for mode,label in [("open","Return to fixed absorption"),("pi","Fixed-gain PI")]:
        r=records[mode]
        axes[0].plot(r["time_h"],100*r["error_AO"],label=label)
        axes[1].plot(r["time_h"],r["rod"],label=label)
    axes[0].axhline(0,color="gray",lw=.8);axes[0].set_ylabel("AO excursion from reference (pp)")
    axes[1].set(xlabel="Time (h)",ylabel="Effective upper absorption")
    for ax in axes:
        ax.axvline(ENABLE,color="gray",ls="--",lw=.8);ax.grid(alpha=.25);ax.legend()
    fig.suptitle("Conceptual PI suppression: same disturbance, nonzero AO reference")
    fig.tight_layout();fig.savefig(OUT/"suppression.png");plt.close(fig)
    sources=[Path(__file__),ROOT/"code/xenon_axial_feedback.py",OUT/"summary.json",OUT/"open.npz",OUT/"pi.npz",OUT/"suppression.png"]
    (OUT/"manifest.json").write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in sources},indent=2),encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
