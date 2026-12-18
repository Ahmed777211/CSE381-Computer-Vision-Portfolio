import numpy as np
from sklearn.model_selection import GroupShuffleSplit

PER_CLASS_TRAIN = 600   # CPU budget: cap training images per class (all classes still balanced-ish)


def make_split(y, g, seed=0):
    """Leaf-grouped split: 70% train / 10% val / 20% test by leaf, then cap train per class."""
    idx = np.arange(len(y))
    gss = GroupShuffleSplit(1, test_size=0.2, random_state=seed)
    trv, te = next(gss.split(idx, y, g))
    gss2 = GroupShuffleSplit(1, test_size=0.125, random_state=seed)
    a, b = next(gss2.split(trv, y[trv], g[trv]))
    tr, va = trv[a], trv[b]
    rng = np.random.default_rng(seed)
    capped = np.concatenate([rng.permutation(tr[y[tr] == c])[:PER_CLASS_TRAIN] for c in np.unique(y)])
    assert not set(g[capped]) & set(g[te]), "leaf leaked across split"
    return rng.permutation(capped), va, te
