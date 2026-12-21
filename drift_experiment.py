# -*- coding: utf-8 -*-
"""
Experiment script for "The Effect of Concept Drift Type on the Performance of
Drift Detection Algorithms" (revised version).

The stream construction, prequential protocol, detector reset rule and
alarm-to-drift matching are identical to the original script used for the
submitted version, with one correction: in the recurring RandomRBF stream the
third segment now returns to the model seed of concept A (previously it
repeated concept B, so the drift at t = 14,000 was not a real concept change).
The additions are:
  * every alarm position of every run is stored (raw_alarms.csv), so that
    all metrics can be recomputed for other tolerance windows / anchors;
  * an optional sensitivity setting per detector (parameter sweep).

Requirements: Python 3.12, river==0.21.0
"""
import itertools, math, random
from river import tree, drift
from river.datasets import synth

N = 20_000
POS_SINGLE = 10_000
POS_RECUR = 7_000
GENERATORS = ["sea", "agrawal", "rbf", "sine"]
MODES = ["abrupt", "gradual", "recurring"]
DETECTORS = ["ADWIN", "DDM", "HDDM_W", "KSWIN", "PageHinkley"]
BINARY = {"DDM", "HDDM_W"}
SEEDS = list(range(1, 11))

# sensitivity parameter swept per detector (default value marked by DEFAULTS)
SWEEP = {
    "ADWIN":       ("delta",            [0.0002, 0.002, 0.02, 0.2]),
    "DDM":         ("drift_threshold",  [2.5, 3.0, 4.0, 5.0]),
    "HDDM_W":      ("drift_confidence", [0.0001, 0.001, 0.01, 0.05]),
    "KSWIN":       ("alpha",            [0.0005, 0.005, 0.05, 0.2]),
    "PageHinkley": ("threshold",        [12.5, 25.0, 50.0, 100.0]),
}
DEFAULTS = {"ADWIN": 0.002, "DDM": 3.0, "HDDM_W": 0.001, "KSWIN": 0.005,
            "PageHinkley": 50.0}


def stream_factories(gen):
    if gen == "sea":
        fa = lambda s, m=None: synth.SEA(variant=0, seed=s)
        fb = lambda s: synth.SEA(variant=2, seed=s)
    elif gen == "agrawal":
        fa = lambda s, m=None: synth.Agrawal(classification_function=0, seed=s)
        fb = lambda s: synth.Agrawal(classification_function=4, seed=s)
    elif gen == "rbf":
        # the concept of RandomRBF is set by seed_model, the sample sequence by
        # seed_sample; m lets concept A return with a new sample sequence
        fa = lambda s, m=None: synth.RandomRBF(seed_model=s if m is None else m, seed_sample=s)
        fb = lambda s: synth.RandomRBF(seed_model=s + 100, seed_sample=s + 100)
    elif gen == "sine":
        fa = lambda s, m=None: synth.Sine(classification_function=0, seed=s)
        fb = lambda s: synth.Sine(classification_function=2, seed=s)
    else:
        raise ValueError(gen)
    return fa, fb


def _islice(gen, n):
    return itertools.islice(iter(gen), n)


def _sigmoid_mix(stream_a, stream_b, position, width, seed):
    """Overflow-safe equivalent of river's ConceptDriftStream (gradual drift)."""
    rng = random.Random(seed)
    it_a, it_b = iter(stream_a), iter(stream_b)
    for i in range(1, N + 1):
        v = -4.0 * (i - position) / width
        v = max(min(v, 700.0), -700.0)
        p_drift = 1.0 / (1.0 + math.exp(v))
        yield next(it_b) if rng.random() < p_drift else next(it_a)


def make_stream(gen, mode, seed):
    fa, fb = stream_factories(gen)
    if mode == "abrupt":
        data = itertools.chain(_islice(fa(seed), POS_SINGLE),
                               _islice(fb(seed + 100), N - POS_SINGLE))
        truths = [POS_SINGLE]
    elif mode == "gradual":
        data = _sigmoid_mix(fa(seed), fb(seed + 100), position=POS_SINGLE,
                            width=2_000, seed=seed)
        truths = [POS_SINGLE]
    elif mode == "recurring":
        data = itertools.chain(_islice(fa(seed), POS_RECUR),
                               _islice(fb(seed + 100), POS_RECUR),
                               _islice(fa(seed + 200, seed), N - 2 * POS_RECUR))
        truths = [POS_RECUR, 2 * POS_RECUR]
    else:
        raise ValueError(mode)
    return data, truths


def make_detector(name, seed, value=None):
    v = DEFAULTS[name] if value is None else value
    if name == "ADWIN":
        return drift.ADWIN(delta=v)
    if name == "DDM":
        return drift.binary.DDM(drift_threshold=v)
    if name == "HDDM_W":
        return drift.binary.HDDM_W(drift_confidence=v,
                                   warning_confidence=max(0.005, 5 * v))
    if name == "KSWIN":
        return drift.KSWIN(alpha=v, seed=seed)
    if name == "PageHinkley":
        return drift.PageHinkley(threshold=v)
    raise ValueError(name)


def run_once(gen, mode, det_name, seed, value=None):
    """Returns the list of alarm positions (1-based sample index)."""
    stream, truths = make_stream(gen, mode, seed)
    model = tree.HoeffdingTreeClassifier()
    det = make_detector(det_name, seed, value)
    alarms = []
    for i, (x, y) in enumerate(stream, start=1):
        y_pred = model.predict_one(x)
        err = 0 if y_pred == y else 1
        det.update(bool(err) if det_name in BINARY else float(err))
        if det.drift_detected:
            alarms.append(i)
            model = tree.HoeffdingTreeClassifier()          # reset learner
            det = make_detector(det_name, seed + i, value)  # reset detector
        model.learn_one(x, y)
    return alarms, truths


def match(alarms, truths, tol=1_000, anchors=None):
    """Original matching rule. anchors optionally replaces the window start."""
    anchors = truths if anchors is None else anchors
    matched, delays, missed = set(), [], 0
    for t0, a0 in zip(truths, anchors):
        window = [a for a in alarms if a0 < a <= a0 + tol]
        if window:
            delays.append(window[0] - t0)
            matched.update(window)
        else:
            delays.append(None)
            missed += 1
    false_alarms = len([a for a in alarms if a not in matched])
    return delays, missed, false_alarms


def work(j):
    """Pool worker: j = (detector, parameter, value, generator, drift_type, seed)."""
    import time as _t
    det, pname, v, gen, mode, seed = j
    t = _t.time()
    alarms, truths = run_once(gen, mode, det, seed, value=v)
    return dict(generator=gen, drift_type=mode, detector=det, seed=seed,
                parameter=pname, value=v, is_default=int(v == DEFAULTS[det]),
                alarms=";".join(map(str, alarms)),
                truths=";".join(map(str, truths)), seconds=round(_t.time() - t, 2))
