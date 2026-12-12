# Low-Frequency Multimodal Human Activity Recognition

Code for the paper:

> S. Akter, J. Medina-Quero, and A. Polo-Rodríguez, "Low-Frequency Multimodal Human Activity Recognition through IMU and 3D Pose Fusion towards Efficient Edge Deployment," International Conference on Activity and Behavior Computing (ABC 2027).

The method aligns inertial (IMU), 3D pose and location signals on a common 4 Hz timeline using causal median binning. It also groups the 3D skeleton into seven anatomical regions (21 channels). Sliding windows are then classified with XGBoost, a linear SVM and a TCN with self-attention. Evaluation uses leave-one-subject-out (LOSO) cross-validation on two datasets: MM-Fit and NCAR/CARECOM.

## Datasets

The datasets are not included in this repository. Please download them from their original sources:

- **MM-Fit:** https://mmfit.github.io/
- **NCAR/CARECOM (Nurse Care Activity Recognition Challenge):** https://ieee-dataport.org/competitions/nurse-care-activity-recognition-challenge (DOI: 10.21227/2cvj-bs21)

Expected layout:

```
lowfreq-multimodal-har/          <- this repository
    *.py
    data/                        <- NCAR/CARECOM
        train/activities_train.csv, accelerometer_train.csv, meditag_train.csv, mocap/segment*.csv
        test/accelerometer_test.csv, meditag_test.csv, mocap/segment*.csv
        activities_test.csv
        processed/               <- created automatically on the first run
    outputs/                     <- created automatically, all results

<any folder>/mm-fit/             <- MM-Fit workouts w00 ... w20
```

The MM-Fit folder is passed with `--data`. In the `run_*.py` scripts it is set in the variable `MMFIT_DATA` near the top of the file. Change it to the location of MM-Fit on your computer before running.

## Environment

Tested with Python 3.14, NumPy 2.4.4, scikit-learn 1.9.1 and XGBoost 3.2.0. The exact versions are listed in `requirements_lock.txt`.

```
pip install -r requirements_lock.txt
```

## Scripts

| Script | What it does |
|---|---|
| `mmfit_loso_lowfreq.py` | Main MM-Fit pipeline: 4 Hz representation, seven pose regions, LOSO with XGBoost, linear SVM or TCN with attention |
| `ncar_loso_lowfreq.py` | Main NCAR/CARECOM pipeline: 4 Hz representation, seven pose regions, acceleration and location, symmetric 8-fold LOSO |
| `ablation_common.py` | Shared helper functions used by the scripts below |
| `mmfit_ablation.py` | MM-Fit with one factor changed at a time: sampling rate (`--fs`), median binning or direct decimation (`--aggregation`), skeletal grouping (`--pose-representation`), modalities (`--modalities`), with or without non-activity (`--include-idle`) |
| `ncar_ablation.py` | The same factors on NCAR/CARECOM |
| `mmfit_native_baseline.py` | MM-Fit: proposed representation vs. full pose at 4 Hz vs. native resolution, on identical windows |
| `ncar_native_baseline.py` | NCAR/CARECOM: proposed representation vs. all 29 markers at 4 Hz vs. all markers at 100 Hz, on identical windows |
| `mmfit_idle_boundary_analysis.py` | MM-Fit with non-activity: errors on windows with a label change vs. windows without |
| `ncar_subject_analysis.py` | Per-subject analysis on NCAR/CARECOM and the confusion-matrix figure |
| `load_table.py` | Transmission rate, storage, input size and inference time of the representations |
| `collect_ablation.py` | Collects all ablation runs into tables and figures |
| `print_pooled.py` | Prints mean LOSO and pooled out-of-fold scores of the main runs |
| `run_rest.py`, `run_ablation.py`, `run_final.py`, `run_native.py`, `run_ncar_native.py` | Run the experiments above in order. Finished runs are skipped, so they can be stopped and restarted |

## How to run

Run all commands from the repository folder:

```
python run_rest.py
python run_ablation.py
python run_final.py
python run_native.py
python run_ncar_native.py
python mmfit_idle_boundary_analysis.py
python load_table.py
python ncar_subject_analysis.py
python collect_ablation.py
python print_pooled.py
```

A single run, for example:

```
python ncar_loso_lowfreq.py --model xgboost --window-seconds 20
python mmfit_ablation.py --data <path-to-mm-fit> --model xgboost --include-idle --window-seconds 5
```

The NCAR/CARECOM native baseline uses about 174,000 features per window. It needs about 4 GB of RAM, and the XGBoost run can take a few hours.

Each run writes a `summary.json` (mean ± between-subject SD and pooled scores), per-fold metrics and out-of-fold predictions to the `outputs/` folder.

## Citation

If you use this code, please cite the paper above.
