#!/usr/bin/env python3
"""
Writes a small synthetic data set in the same format as the production data,
so the workflow can be tried without the confidential data of the paper.

All numbers here are made up. They only mimic the structure of the real
problem: four cavities, a shift between material lots that moves both the
quality and some process responses, and a few signals with a real effect.
Results on this data say nothing about the gear in the paper.

    python make_example_data.py
    python KAN_ToleranceWindows.py --data example_data --out results_example --quick
"""

import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_data")
N_LOTS = 12
rng = np.random.default_rng(2026)

# invented set-up sheet: a blank nominal means the sheet gives a set range,
# and the production median is then used as the centre
TOLERANCES = pd.DataFrame([
    ("ActTimCycle", 60.0, 57.0, 63.0, "Cycle time 60 +/- 3 s"),
    ("ActTimPlastification", None, 10.5, 13.5, "Dosing time 11.5-12.5 +/- 1 s"),
    ("ActVolMaterialCushion", None, 7.5, 10.5, "Cushion 8.5-9.5 +/- 1 cm3"),
    ("ActVolSwitchOver", None, 18.5, 21.5, "Switch-over 19.5-20.5 +/- 1 cm3"),
    ("ActPrsInjectionMax", None, 800.0, 1000.0, "Max. inj. pressure 850-950 +/- 50 bar"),
    ("ActTmpBarrelZone3", 260.0, 252.0, 268.0, "Barrel zone 3 260 +/- 8 degC"),
    ("ActTmpMoldZone1", 70.0, 65.0, 75.0, "Mold zone 1 70 +/- 5 degC"),
    ("ActTmpCoolingUnit5", 60.0, 55.0, 65.0, "TCU 5 60 +/- 5 degC"),
    ("ActFlwCoolingUnit2", None, 3.0, 7.0, "TCU 2 flow 4-6 +/- 1 l/min"),
    ("ActFlwCoolingUnit5", None, 3.5, 8.5, "TCU 5 flow 4.5-7.5 +/- 1 l/min"),
], columns=["signal", "nominal", "tol_min", "tol_max", "setup_sheet_entry"])


def shots_for_lot(lot_id, n_shots, visc, flow_shift, first_shot):
    """Machine signals of n_shots shots from one material lot."""
    n = n_shots
    s = pd.DataFrame({
        "ID_Zk": np.arange(first_shot, first_shot + n),
        "BatchNumberResin": lot_id,
        "ActTimCycle": 60.0 + rng.normal(0, 0.1, n),
        "ActTimPlastification": 12.0 + 0.35 * visc + rng.normal(0, 0.15, n),
        "ActVolMaterialCushion": 9.0 + 0.25 * visc + rng.normal(0, 0.15, n),
        "ActVolSwitchOver": 20.0 + 0.3 * visc + rng.normal(0, 0.12, n),
        "ActPrsInjectionMax": 900.0 + 22.0 * visc + rng.normal(0, 6.0, n),
        "ActTmpBarrelZone3": 260.0 + rng.normal(0, 0.6, n),
        "ActTmpMoldZone1": 70.0 + rng.normal(0, 0.4, n),
        "ActTmpCoolingUnit5": 60.0 + rng.normal(0, 0.3, n),
        "ActFlwCoolingUnit2": 5.0 + rng.normal(0, 0.15, n),
        "ActFlwCoolingUnit5": 6.0 + flow_shift + rng.normal(0, 0.25, n),
    })
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    visc = rng.normal(0, 1, N_LOTS)              # lot-to-lot shift in melt viscosity
    flow_shift = rng.normal(0, 0.5, N_LOTS)      # operators retune the coolant flow now and then
    lots = [str(1001 + i) for i in range(N_LOTS)]
    cav_gd = np.array([0.006, -0.004, 0.002, -0.004])
    cav_tf = np.array([150.0, -50.0, -150.0, 50.0])

    for name, shots_range, quality in (
        ("GearDiameter_TrainingData.csv", (70, 100), "GD"),
        ("TensileForce_TrainingData.csv", (34, 46), "TF"),
    ):
        frames, first = [], 1
        for i, lot in enumerate(lots):
            n = int(rng.integers(*shots_range))
            s = shots_for_lot(lot, n, visc[i], flow_shift[i], first)
            first += n
            frames.append(s)
        shots = pd.concat(frames, ignore_index=True)
        lot_idx = shots["BatchNumberResin"].map({lot: i for i, lot in enumerate(lots)}).values
        parts = shots.loc[shots.index.repeat(4)].reset_index(drop=True)
        parts["CavityNumber"] = np.tile([1, 2, 3, 4], len(shots))
        cav = parts["CavityNumber"].values - 1
        li = np.repeat(lot_idx, 4)
        flow = parts["ActFlwCoolingUnit5"].values - 6.0
        cushion = parts["ActVolMaterialCushion"].values - 9.0
        pres = parts["ActPrsInjectionMax"].values - 900.0
        mold = parts["ActTmpMoldZone1"].values - 70.0
        if quality == "GD":
            # diameter in mm, spec 49.94 to 50.06
            value = (50.0 + cav_gd[cav] + 0.006 * visc[li] - 0.006 * flow - 0.01 * cushion ** 2
                     + rng.normal(0, 0.006, len(parts)))
            parts["Value"] = value.round(4)
        else:
            # force in N, lower limit 7000
            value = (9500.0 + cav_tf[cav] + 6.0 * pres + 120.0 * mold
                     + rng.normal(0, 220.0, len(parts)))
            parts["Value"] = value.round(0)
        cols = ["ID_Zk", "CavityNumber", "BatchNumberResin", "Value"] + list(TOLERANCES.signal)
        parts[cols].to_csv(os.path.join(OUT, name), index=False)
        print(f"{name}: {len(parts)} parts, {len(shots)} shots, {N_LOTS} material lots")

    TOLERANCES.to_csv(os.path.join(OUT, "Process_Tolerances.csv"), index=False)
    pd.DataFrame({"characteristic": ["GD", "TF"], "LSL": [49.94, 7000.0], "USL": [50.06, None]}).to_csv(
        os.path.join(OUT, "Specification_Limits.csv"), index=False)
    print("Written to", OUT)


if __name__ == "__main__":
    main()
