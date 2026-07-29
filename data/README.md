# Data preparation

Datasets are intentionally excluded from this repository. Create this directory
layout before running an experiment (filenames are case-sensitive on Linux):

```text
data/
|-- adult.data
|-- bank.csv
|-- covtype.data.gz
|-- creditcard.csv
|-- poker-hand-training.csv
`-- poker-hand-testing.csv
```

## Main benchmark datasets

| CLI name | Source | Required local file | Preparation |
|---|---|---|---|
| `aci` | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) | `adult.data` | Download the original training file and keep its name. |
| `bm` | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | `bank.csv` | Extract `bank.zip`; copy `bank-full.csv` to this directory and rename it to `bank.csv`. Keep the semicolon delimiter unchanged. |
| `covtype` | [UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype) | `covtype.data.gz` (optional) | Keep the original gzip file. If absent, the loader calls scikit-learn's `fetch_covtype`, which downloads and caches the same dataset automatically. |
| `credit_card` | [Kaggle/ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | `creditcard.csv` | Download and extract the Kaggle archive; do not rename columns. Kaggle authentication may be required. |
| `poker` | [UCI Poker Hand](https://archive.ics.uci.edu/dataset/158/poker+hand) | two CSV files shown above | Rename `poker-hand-training-true.data` to `poker-hand-training.csv` and `poker-hand-testing.data` to `poker-hand-testing.csv`. The files have no header; do not add one. |

Example Kaggle CLI download for Credit Card (after configuring a Kaggle API token):

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud -p data
unzip data/creditcardfraud.zip -d data
```

The small pickle files under `mappings/` are feature-conversion metadata, not
raw observations, and are included for deterministic preprocessing. If they are
removed, supported categorical loaders can rebuild them from the raw dataset.

## Data integrity checks

From the repository root, confirm the expected files before a run:

```bash
python -c "from pathlib import Path; names=['adult.data','bank.csv','creditcard.csv','poker-hand-training.csv','poker-hand-testing.csv']; print({n:(Path('data')/n).exists() for n in names})"
```

Do not commit downloaded data. The root `.gitignore` excludes `data/*` except
this file.
