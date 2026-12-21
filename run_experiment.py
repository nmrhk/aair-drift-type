# -*- coding: utf-8 -*-
"""
Runs all 2,400 detector runs (5 detectors x 4 settings x 4 generators x
3 drift types x 10 seeds) and writes raw_alarms.csv.

    python run_experiment.py [n_processes]

The 600 runs with is_default == 1 are the main experiment; the other 1,800
form the parameter sweep. Runtime: about one hour with 2 processes.

"""
import sys, itertools, csv
from multiprocessing import Pool
import drift_experiment as E

if __name__ == "__main__":
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = [(det, E.SWEEP[det][0], v, gen, mode, seed)
            for det in E.DETECTORS for v in E.SWEEP[det][1]
            for gen in E.GENERATORS for mode in E.MODES for seed in E.SEEDS]
    with Pool(n_proc) as pool:
        rows = pool.map(E.work, jobs, chunksize=4)
    with open("raw_alarms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(len(rows), "runs written to raw_alarms.csv")
