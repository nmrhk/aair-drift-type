# The Effect of Concept Drift Type on the Performance of Drift Detection Algorithms

Code and data for the article:

Kahraman A. "The Effect of Concept Drift Type on the Performance of Drift Detection
Algorithms: An Experimental Study on Synthetic Streams", *Advances in Artificial
Intelligence Research* 6 (ICAIAME 2026) (2026) 341–353.
https://doi.org/10.54569/aair.2093518

Section, table and figure numbers below refer to the published article.

## Files

| File | Content |
|---|---|
| `drift_experiment.py` | Stream construction (SEA, Agrawal, RandomRBF, Sine; abrupt, gradual, recurring), prequential protocol with a Hoeffding Tree, detector configuration and reset rule, alarm-to-drift matching |
| `run_experiment.py` | Runs all 2,400 runs and writes `raw_alarms.csv` |
| `raw_alarms.csv` | One row per run: generator, drift type, detector, seed, swept parameter and value, `is_default`, every alarm position (`;`-separated), true drift positions, run time |
| `analysis.py` | Matching under any tolerance window / anchor, Friedman and Holm-corrected Wilcoxon tests (pooled over drift types with the 40 (generator, seed) pairs as blocks, and within each drift type), aligned rank transform (ART) ANOVA with (generator, seed) as subject (aligned values, and the paired differences of the Wilcoxon tests, rounded to 8 decimals before ranking, as in ARTool), Greenhouse–Geisser correction, split-plot check, paired permutation test |
| `reproduce_analysis.py` | Recomputes from `raw_alarms.csv` every statistic in Section 5.2, the leave-one-generator-out check in Section 5.3, Tables 2–6, the counts of gradual misses with alarms near the transition centre (Section 5.4), the DDM alarm counts under gradual drift (Section 5.5) and the data behind Figure 4 and the matched-false-alarm comparison |
| `make_figures.py` | Draws Figures 3 and 4 from `raw_alarms.csv` |
| `requirements.txt` | Software environment |

## Settings

* Stream length 20,000; abrupt and gradual drift at t = 10,000 (gradual: sigmoid, width 2,000); recurring A→B→A at 7,000 and 14,000.
* Random seeds: 1, 2, …, 10 (stream and detector); after an alarm at sample position i, the detector is re-created with seed s + i. The same seed gives the same concept A stream in all three drift types, so runs are paired by (generator, seed).
* RandomRBF: concept A has model seed s, concept B model seed s + 200; in the recurring stream the third segment returns to model seed s with a new sample seed (s + 200). An earlier version of the script repeated concept B in that segment; the 200 affected runs were re-run and are included here.
* Default detector settings (river 0.21.0 defaults) are the rows with `is_default = 1` (600 runs).
* Parameter sweep (four values per detector, default included): ADWIN `delta`, DDM `drift_threshold`, HDDM_W `drift_confidence`, KSWIN `alpha`, Page–Hinkley `threshold` (see `SWEEP` in `drift_experiment.py`).
* Main evaluation convention: tolerance window (t*, t* + 1,000]; gradual drift anchored at the centre of the transition.

## Reproducing

```
pip install -r requirements.txt
python run_experiment.py 2          # optional, ~1 h; rewrites raw_alarms.csv
python reproduce_analysis.py raw_alarms.csv reproduced
python make_figures.py raw_alarms.csv figs
```

`reproduce_analysis.py` takes a few seconds and writes the tables as CSV files to `reproduced/`.

## License

Code: MIT License (see `LICENSE`). If you use the code or data, please cite the article above.
