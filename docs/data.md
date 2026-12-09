# Data and model card

| Archive | Contents | Role |
| --- | --- | --- |
| `observations205.zip` | 64 simulated issue-time scan histories and native clocks | Input to all three methods |
| `references205.zip` | 64 held-out DONJON/REP900 cases, with three-dimensional inventories and power | Numerical reference |
| `predictions205.zip` | Frozen predictions from all three methods | Array-level parity |
| `coefficients205.npz` | Geometry, volume weights and calibrated baselines | Frozen inference |
| `observer-training.zip` | 44 train and 12 development cache files | Refit the attention observer |

File sizes, hashes and destinations are in [assets.json](../assets.json). The [stage-205 split](../research/validation205/split205.json) records loadings, parent history groups, issue time and power changes. Keep windows from a parent history together when creating new splits.

## Arrays and units

The scan emulates an eight-hour window with 17 half-hour times, 16 radial positions and three axial bands. It contains 276 scheduled thermal-flux readings per case and the relevant operational inputs.

The core has 29 axial layers and 157 radial assemblies. The reference files contain `time_h`, `ix`, `power` and operating variables such as `power_mw`. Inventory axis 1 of `ix` is iodine then xenon. The flattened spatial axis is layer-major with 4,553 cells. Replayed `xe` contains hourly xenon fields for 0–72 h from issue. `q` contains relative power at final return to rated power and 24 and 48 h after it. `initial` contains the estimated iodine and xenon fields at issue. ZIP files group NPZ payloads by case. Read NPZ files with `numpy.load(..., allow_pickle=False)`.

## Frozen model

The [model receipt](../research/validation205/models205.json) records the frozen inputs. The attention observer averages seeds 18801, 18802 and 18803 in `Corr-Diag-s3`. The fixed-gate CfC method and equal-parameter MLP share this observer and H4. Space-time interpolation uses the same observation records and its own calibration fit.

`python replay.py --verify` compares full arrays against the sealed predictions. [score205.py](../research/validation205/score205.py) contains event matching and group-level aggregation. [results205.json](../research/validation205/results205.json) includes frozen scores and true-initial-state diagnostics.

The data are project simulations from a research adaptation of the REP900 PWR input and DONJON/TRIVAC. The release covers frozen replay, observer training and analysis. New full-order simulations require a separate licensed solver and cross-section setup. The one-dimensional model follows the approach of [Mercier et al. (2020)](https://doi.org/10.1051/epjn/2020009).

The public checkout uses replay.py for local validation. Archived protocol receipts record the original study configuration. Historical machine-specific directory names are generalized in the public sources and path-provenance metadata. The checkpoints and numbered evaluation archives retain their original bytes.
