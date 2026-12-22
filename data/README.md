# Dataset access

**Combined Cycle Power Plant** — UCI Machine Learning Repository, dataset #294
https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant
Donated by Pınar Tüfekci (Namık Kemal University) and Heysem Kaya (Boğaziçi University), 2014.

This is a public dataset; `Folds5x2_pp.xlsx` is included in this folder with attribution so the notebooks run
out of the box (see the UCI page for its licence terms). To download it yourself instead:

1. Open the UCI page above and click **Download**.
2. Unzip the archive and copy `Folds5x2_pp.xlsx` into this `data/` folder.

Alternatively, with Python:

```python
from ucimlrepo import fetch_ucirepo   # pip install ucimlrepo
ccpp = fetch_ucirepo(id=294)          # returns one sheet only; the notebooks need the full .xlsx
```

## Contents
| Column | Meaning | Unit |
|---|---|---|
| AT | Ambient temperature | °C |
| V | Exhaust vacuum | cm Hg |
| AP | Ambient pressure | mbar |
| RH | Relative humidity | % |
| PE | Net hourly electrical energy output (target) | MW |

9,568 hourly averages, 2006–2011, plant at full load. The workbook has five sheets: the same rows
shuffled five times, used for the 5×2-fold cross-validation of Tüfekci (2014).

Citation: Tüfekci, P. & Kaya, H. (2014). Combined Cycle Power Plant [Dataset]. UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant
