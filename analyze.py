"""Compare archived BUS-stop accuracy with a majority-class baseline."""
from collections import Counter
from pathlib import Path
import re
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def summarize(setting):
    log = ROOT / "logs" / f"{setting}_main_test.log"
    scores, baselines = {}, []
    for line in log.read_text().splitlines():
        run, accuracy = re.search(
            rf"SST-2/{setting}/(\d+) -> tst_acc : ([0-9.]+)", line
        ).groups()
        if run in scores:
            raise ValueError(f"Duplicate run {run}")
        scores[run] = float(accuracy)
        test = ROOT / "data" / "SST-2" / setting / run / "test_with_gold.tsv"
        rows = test.read_text(encoding="utf-8").splitlines()[1:]
        counts = Counter(row.split("\t", 1)[0] for row in rows)
        if set(counts) != {"0", "1"}:
            raise ValueError(f"Unexpected labels in {test}")
        baselines.append(max(counts.values()) / len(rows))
    if set(scores) != set("01234"):
        raise ValueError("Expected runs 0 through 4")
    avg = mean(scores.values())
    base = mean(baselines)
    print(f"{setting}: accuracy {avg:.2%}, sample SD {stdev(scores.values()):.2%}, "
          f"majority {base:.2%}, gap {(avg-base)*100:.2f} pp")


if __name__ == "__main__":
    for split in ("bal", "imbal"):
        summarize(split)
