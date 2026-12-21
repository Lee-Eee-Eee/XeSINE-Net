# XeSINE-Net

**State Inference and Nuclide Evolution** estimates three-dimensional iodine and xenon inventories from sparse simulated thermal-flux scans and forecasts xenon evolution and relative power shape in a PWR benchmark.

[中文](README.md) · [Data and model card](docs/data.md) · [Release downloads](https://github.com/Lee-Eee-Eee/XeSINE-Net/releases/tag/v0.1.0)

The frozen pipeline combines a cross-attention observer, a Bateman midpoint integrator with fixed-gate CfC correction of two reaction rates, and the H4 reduced-order power readout.

Stage 205 contains 32 independent histories paired across two calibrated loadings, for 64 DONJON/REP900 trajectories of 72 hours. The integrated model, space-time interpolation and equal-parameter MLP matched 9, 6 and 9 of 11 reference cycles, with 7, 16 and 4 false positives among 53 cycle-negative trajectories. Matching used a six-hour tolerance. The results describe simulated L0/L1 conditions.

## Reproduce

~~~sh
python -m pip install -r requirements.txt
python fetch_assets.py inference
python replay.py --case X20509_L0
~~~

Use `python fetch_assets.py evaluation` to obtain the full reference and prediction archives and add `--verify` to compare output arrays against the archive. Use `python fetch_assets.py training` followed by `python train_observer.py --seed 18801` to refit the attention observer. The separate [one-dimensional model](docs/axial.md) and its archived data are included in Git.

Original code and trained weights use [MITNC-1.0](LICENSE), and original simulation data use [CC BY 4.0](DATA_LICENSE.md). The vendored CfC cell retains its [Apache-2.0 license](research/rep900_factorial113/vendor/NCPS_LICENSE).
