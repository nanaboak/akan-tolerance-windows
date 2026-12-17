# Input files

The production data used in the paper belong to the industrial partner and are not part of this repository. To run the code on your own process, put four files in this folder (or in any folder you pass with `--data`).

## 1. Quality data: `GearDiameter_TrainingData.csv` and `TensileForce_TrainingData.csv`

One row per measured part. The column names are fixed in the script (`SHOT`, `CAV`, `LOT`, `Y`), so either use these names or change the four constants near the top of `KAN_ToleranceWindows.py`.

| Column | Meaning |
|---|---|
| `ID_Zk` | Shot (cycle) identifier. All parts of one shot share it. |
| `CavityNumber` | Cavity of the part, 1 to 4 |
| `BatchNumberResin` | Material lot of the polymer |
| `Value` | Measured quality characteristic (mm for gear diameter, N for tensile force) |
| `Act...` | Machine signals of the shot, one column each, for example |



To use other characteristics, edit the `CHARACTERISTICS` dictionary in the script. The keys there must match the `characteristic` column of the specification file.

## 2. `Specification_Limits.csv`

```
characteristic,LSL,USL

```

Leave a limit empty for a one-sided specification. The values shown are the ones given in the paper.

## 3. `Process_Tolerances.csv`

The set-up sheet, one row per machine signal. Start from `Process_Tolerances_TEMPLATE.csv`.

| Column | Meaning |
|---|---|
| `signal` | Column name of the signal in the quality data |
| `nominal` | Set value. Leave empty if the sheet gives a set range, the production median is then used as the centre. |
| `tol_min`, `tol_max` | Lower and upper tolerance limit in machine units. These become -1 and +1 in set-up sheet units. |
| `setup_sheet_entry` | Optional free text, copied to the machine-units table of the results |

Signals without both tolerance limits are skipped. 


