# Reproducibility package for decentralized UAV scheduling

This repository accompanies the manuscript *When Do Structural Priors Improve
Generalization in Decentralized Unmanned-Aerial-Vehicle Scheduling? A Controlled
Multi-Condition Evaluation*. It contains the complete implementation, the
analysis scripts, and the result artifacts used in the reported tables and
figures.

## Scope of the data

The primary Urban Drone Traffic Dataset is a public **simulated** urban drone
traffic dataset. It supplies the primary mobility and generated spatial-demand
scenarios; the radio channel and diurnal demand profile are explicitly modeled
in `env.py`. It is available at https://doi.org/10.5281/zenodo.20730170.

The external-mobility check uses GrapeSLAM's separately recorded real UAV
flights (CC BY 4.0), available at https://doi.org/10.5281/zenodo.14979685. It
tests only mobility-source transfer: each multi-UAV trace synchronizes
independently recorded flights by normalized flight progress, while the primary
demand and channel model are retained. It is not a concurrent multi-UAV radio
trace or an end-to-end field deployment.

## Quick start

Use Python 3.10 or newer. A CPU-only PyTorch installation is sufficient.

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

Set `SD_ROOT` to the local directory holding the Urban Drone Traffic Dataset
before running experiments. The experiment scripts read this variable through
`sd_data.py`.

```powershell
$env:SD_ROOT = 'D:\\path\\to\\urban-drone-traffic-dataset'
python download_grapeslam.py --verify
python run_grapeslam_transfer.py --workers 4
python make_grapeslam_transfer.py
python profile_deployment_cost.py
```

`download_grapeslam.py` downloads and verifies the 24 external flight files;
it does not redistribute them. The completed raw external-transfer results,
its generated LaTeX fragment, the deployment-cost profile, the full primary
result JSON files, and analysis figures are included under `results/` and
`figures/`.

## Layout

- `env.py`, `kairos_train.py`, `baselines_real.py`: environment, learner, and
  baseline implementations.
- `run_*.py`: deterministic experiment runners.
- `make_*.py`, `*_analysis.py`: table, figure, and statistical-analysis scripts.
- `results/`: raw per-seed result artifacts and generated table fragments.
- `figures/`: PDF figures included in the manuscript.

## Reproducibility notes

All numerical claims in the manuscript should be regenerated from the included
raw artifacts or rerun with the documented fixed seeds. Result files identify
the configuration and seed in their filenames. The external transfer and
deployment-profile scripts were added for the EAAI revision and are included in
this release candidate.

Before public release, set the repository's citation metadata and create a
versioned archival release (for example through Zenodo) so that the final DOI
can be inserted into the title page and manuscript's post-acceptance data
statement.
