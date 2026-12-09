"""Run the stage-205 frozen methods offline from issue-time observations."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research/validation205"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", metavar="ID", help="Repeat to run several cases.")
    parser.add_argument("--all", action="store_true", help="Recompute all 64 registered trajectories.")
    parser.add_argument("--verify", action="store_true", help="Compare full arrays with archived predictions.")
    parser.add_argument("--score", action="store_true", help="Run the registered reference scoring.")
    parser.add_argument("--out", type=Path, default=ROOT / "replay_output")
    args = parser.parse_args()

    import forecast205 as pipeline
    from archive205 import REFS
    from score205 import case_result, overview, payload

    rows = {row["case"]: row for row in pipeline.read(pipeline.SPLIT)["cases"]}
    names = list(rows) if args.all else args.case or ["X20509_L0"]
    if set(names) - set(rows):
        parser.error("Unknown case IDs: " + ", ".join(sorted(set(names) - set(rows))))
    required = [pipeline.OBS, pipeline.BACKEND]
    if args.verify:
        required.append(pipeline.PRED)
    if args.score:
        required.append(REFS)
    for path in required:
        if not path.is_file():
            parser.error(f"Missing {path.name}. Run python fetch_assets.py "
                         f"{'evaluation' if args.verify or args.score else 'inference'}.")
    pipeline.configure()
    lock = pipeline.read(pipeline.LOCK)
    frozen = pipeline.Frozen(lock["model_config"])
    np = pipeline.np
    scored = {}
    octants = pipeline.archival.geometry() if args.score else None
    for name in names:
        with ZipFile(pipeline.OBS) as archive:
            raw = archive.read(f"{name}/observation.npz")
            clocks = pipeline.original.json_member(archive, f"{name}/audit.json")
        request = pipeline.original.make_request(rows[name], raw)
        native = np.asarray(clocks["future_time_h"])
        status, forecast = frozen.predict(rows[name], request, native)
        if set(forecast) != set(pipeline.METHODS) or set(status.values()) != {"ok"}:
            raise RuntimeError(f"{name}: {status}")
        if args.verify:
            with ZipFile(pipeline.PRED) as archive:
                for method, fields in forecast.items():
                    expected = payload(archive, f"{name}/{method}.npz")
                    for key, value in fields.items():
                        np.testing.assert_allclose(value, expected[key], rtol=1e-6, atol=1e-8)
        target = args.out / name
        target.mkdir(parents=True, exist_ok=True)
        for method, fields in forecast.items():
            np.savez_compressed(target / f"{method}.npz", **fields)
        if args.score:
            with ZipFile(REFS) as archive:
                truth = payload(archive, f"{name}/trajectory.npz")
            available = truth["time_h"] >= 0
            truth = {key: truth[key][available] for key in ("time_h", "ix", "power")}
            np.testing.assert_array_equal(truth["time_h"], native)
            scored[name] = case_result(rows[name], truth, forecast, frozen, raw, native, octants)
        print(f"{name}: {', '.join(pipeline.METHODS)}" + (" (archive parity)" if args.verify else ""),
              flush=True)
    if args.score:
        report = {"cases": scored, "summary": overview(scored)}
        (args.out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
