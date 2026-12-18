# BUS-stop on SST-2

How much does sentiment classification accuracy tell us when one label dominates the test set?

[analyze.py](analyze.py) compares ten archived BUS-stop runs with a simple reference point. For each test split, how often would a classifier be right if it always predicted the most common label?

| SST-2 test set | Mean accuracy | Sample SD | Majority baseline | Margin |
| --- | ---: | ---: | ---: | ---: |
| Balanced | 83.69% | 2.13 pp | 50.08% | +33.61 pp |
| 80% positive | 86.56% | 2.99 pp | 80.00% | +6.56 pp |

**The higher accuracy comes with a smaller margin.** On the second test set, predicting “positive” every time already gets four out of five examples right. The aggregate logs cannot tell us how well the model recognizes negative reviews. That would require per-class results or individual predictions.

## Reproduce the analysis

Run `python3 analyze.py` from the repository root with Python 3.9 or newer. The script uses only the standard library. It reads the [balanced](logs/bal_main_test.log) and [imbalanced](logs/imbal_main_test.log) logs, matches each run to its [test labels](data/SST-2), and averages five runs per setting. SD measures variation across runs. All margins are in percentage points. The majority baseline uses the observed test distribution as a descriptive reference.

## Research credit

The model, data splits and training logs come from [Choi and Lee, ACL 2022](https://aclanthology.org/2022.acl-long.52/). The addition here is a secondary analysis of those results. No model was retrained for this comparison.

[Original BUS-stop repository](https://github.com/DMCB-GIST/BUS-stop/) · [Authors’ setup instructions and non-commercial use terms](ReadMe.txt)
