# PhysiChem

**Molecular property prediction with interpretable physicochemical contributions.**

PhysiChem combines TabPFN with a linear model to show how 15 physicochemical descriptors raise or lower each prediction relative to a molecule-specific baseline.

## Quick start

Run from the project directory with Python 3.10.

```sh
python -m pip install -r requirements.txt
python physichem.py
```

The default CPU run fits the linear model using saved TabPFN outputs and fusion weights. It writes predictions, baselines and signed contributions to `predictions.csv`. Add the contributions to the baseline to obtain the predicted property for regression or the log odds for classification.

Use `--endpoint` to run one [TDC](https://tdcommons.ai/) dataset. Choose from `freesolv`, `ppbr`, `caco2`, `bbb`, `pampa` and `pgp`.

## Training

Run TabPFN and select the fusion weight by cross-validation.

```sh
python -m pip install torch==2.5.1 tabpfn==2.0.9 rdkit==2024.3.5
python physichem.py --refit --endpoint freesolv --fit 1 --output freesolv.csv
```

Set `PHYSCHEM_TABPFN_DIR` to use local weights.

To train on a split with precomputed features, follow this FreeSolv example.

```sh
python reproduction/run.py --export freesolv --fit 1
python train.py --task regression --input data/freesolv__1.npz
```

## Analysis

Run `python reproduction/run.py` to compute performance metrics from saved predictions, inspect PAMPA molecule 26 and analyse [855 FreeSolv pairs](reproduction/pairs.csv).

## License

The [MIT license](LICENSE) covers the code. The [FreeSolv](https://github.com/MobleyLab/FreeSolv) adaptation includes features, splits and matched pairs and is available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
