# Process tolerance windows from production data with additive Kolmogorov-Arnold networks

Code for the paper

> P.N. Boakye, H. Hafizh, P. Lohar, A.P.P. Abdul Majeed. *Deriving Process Tolerance Windows from Production Data for Injection Molding Using Additive Kolmogorov-Arnold Networks.* Journal of Manufacturing Processes (submitted).

The script learns one curve per machine signal with an additive Kolmogorov-Arnold network (AKAN), turns each curve into a predicted worst-cavity Cpk profile and reports the range of the signal in which Cpk stays at or above 1.33. Each window is split into a part confirmed by the data and an extrapolated part that still needs a trial. Windows of several quality characteristics are joined, checked with all signals varying at once, and the whole analysis is repeated on training sets drawn from 1, 2, 4 or 8 material lots to see how many lots the data must cover.

## Contents

| File | What it is |
|---|---|
| `KAN_ToleranceWindows.py` | The complete study: data loading, AKAN, windows, joint check, material-lot study, all figures and tables |
| `make_example_data.py` | Writes a synthetic data set in the same format, so the code can be run without the confidential production data |
| `data/README.md` | Description of the input files |
| `data/Process_Tolerances_TEMPLATE.csv` | Empty set-up sheet to fill in |
| `data/Specification_Limits.csv` | Specification limits of the two characteristics in the paper |
| `requirements.txt` | Python packages |

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/GITHUB-USERNAME/akan-tolerance-windows.git
cd akan-tolerance-windows
pip install -r requirements.txt
```

The networks have fewer than 60 parameters, so everything runs on the CPU. If you only want the CPU build of PyTorch, install it first with `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Quick start with synthetic data

```bash
python make_example_data.py
python KAN_ToleranceWindows.py --data example_data --out results_example --quick
```

`--quick` uses fewer epochs and training sets and takes a few minutes. Drop it for the full study. The synthetic data are invented and only show that the workflow runs. They have nothing to do with the results in the paper.

## Running on your own data

Put your files in `data/` as described in [data/README.md](data/README.md), then

```bash
python KAN_ToleranceWindows.py            # full study
python KAN_ToleranceWindows.py --quick    # short test run
python KAN_ToleranceWindows.py --figures  # redraw the figures from results/figure_data.pkl
python KAN_ToleranceWindows.py --env      # print the software environment
```

The full study trains about 2,000 small networks and took about 13 minutes on a laptop with four CPU threads. Do not start two runs at the same time on a small machine, PyTorch slows down a lot when its threads compete for the same cores.

## Output

Everything goes to `results/` (or the folder given with `--out`).

| File | Content |
|---|---|
| `tables/Table_Datasets_and_Models.csv` | Data sets, selected signals, cross-validated error (Tables 2 and 4) |
| `tables/Table_SignalRanking.csv` | Permutation importance of all candidate signals |
| `tables/Table_RangeUsed.csv` | Share of each set-up tolerance used in production (Fig. 2) |
| `tables/Table_Windows_Coded.csv` | Windows per characteristic and joint windows in set-up sheet units (Fig. 5) |
| `tables/Windows_MachineUnits.csv` | The joint windows in machine units, for the shop floor |
| `tables/Table_TradeOff.csv` | Trade-off on the shared signals (Table 5) |
| `tables/Table_JointCheck.csv` | Monte Carlo joint assessment (Table 6) |
| `tables/Table_MonteCarloDraws.csv` | Check of the number of Monte Carlo draws |
| `tables/Table_LotStudy_AllRuns.csv`, `Table_LotStudy_Summary.csv` | Material-lot resampling study (Fig. 6) |
| `tables/Table_LearnedCurves.csv` | Summary of the curves in Fig. 7 |
| `figures/Fig1_Framework` to `Fig7_LearnedCurves` | All figures of the paper as PNG and PDF |
| `manuscript_numbers.json` | Every number quoted in the paper |
| `run_log.txt`, `environment.txt` | Log and software environment of the run |

## Reproducibility

All random seeds are fixed (0, 1 and 2 for the three networks, 42 for the folds and the Monte Carlo draws, 42 and 43 for drawing the training sets of the material-lot study). The results in the paper were produced with Python 3.12.2, NumPy 2.5.1, pandas 2.2.2, SciPy 1.17.1, Matplotlib 3.10.3 and PyTorch 2.12.0 on Windows 11. A rerun of the full study with this code on Linux, with Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2 and PyTorch 2.15.0, gave the same numbers to five significant digits. The only exception were 2 of the 160 resampling runs, where the last selected signal changed, which moved two medians in Fig. 6b by 0.01 and 0.06 (tensile force with four lots, gear diameter with two lots). Floating-point results can differ in the last digits between machines, for example with another number of CPU threads.

## Data availability

The production data belong to the industrial partner and can be requested from the corresponding author, subject to the partner's permission.

## Citation

If you use this code, please cite the paper above and the archived version of the code:

> Boakye, P.N., Hafizh, H., Lohar, P., Abdul Majeed, A.P.P. (2026). akan-tolerance-windows (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX

GitHub shows the same entry under "Cite this repository", taken from `CITATION.cff`.

## License

MIT, see [LICENSE](LICENSE).
