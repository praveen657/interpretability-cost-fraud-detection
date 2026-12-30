# Data

The data are not redistributed here. `python code/get_data.py` downloads both files, checks their SHA-256 checksums and writes `creditcard.parquet` and `paysim.parquet` to this folder.

| Dataset | Source | Raw file | SHA-256 |
|:--|:--|:--|:--|
| ULB credit card fraud (Dal Pozzolo et al., 2015) | [OpenML dataset 1597](https://www.openml.org/d/1597) | `creditcard.arff` | `fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a` |
| PaySim (Lopez-Rojas et al., 2016) | [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), mirrored on [Hugging Face](https://huggingface.co/datasets/vitaliy-sharandin/synthetic-fraud-detection) | `paysim.csv` | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` |

The Hugging Face mirror is identical to the Kaggle file, including row order, and needs no login. Row order matters because the 800,000-row PaySim sample is drawn by position with a fixed seed.

Use of the data is subject to the licences on the source pages (ULB: Database Contents License via Kaggle/OpenML; PaySim: CC BY-SA 4.0).
