# Datasets

Both files are real, publicly available datasets from the UCI Machine Learning Repository.
They are stored here unchanged so that every notebook runs offline and reproduces the reported numbers.

| File | Dataset | Original source | Copy obtained from | Rows | SHA-256 |
|---|---|---|---|---|---|
| `raw/adult.csv` | Adult (Census Income) — classification (Q1, Q2, Q4, Q5) | https://archive.ics.uci.edu/dataset/2/adult (Becker & Kohavi, 1996) | https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv (UCI `adult.data` + `adult.test` concatenated, no header) | 48,842 | `21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2` |
| `raw/auto_mpg.csv` | Auto MPG — regression (Q3) | https://archive.ics.uci.edu/dataset/9/auto+mpg (Quinlan, 1993) | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv | 398 | `c14b8b855ea7ee86cb9736bf8caaf281c4685ca08826f3eb2acaccaaf40f0d5a` |

Consistency checks against the UCI documentation: Adult has 48,842 records (32,561 + 16,281) with 23.9% `>50K`;
Auto MPG has 398 cars with 6 missing `horsepower` values.

`splits/adult_split.csv` stores the fixed train/validation/test partition (row ids after removing the 52 exact
duplicates) created in Q1 with `SEED = 463`. It is regenerated identically by `src/common.make_adult_split`.
