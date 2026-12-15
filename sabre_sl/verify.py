from pathlib import Path
from .metrics import pairs, compute_internal_metrics
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import argparse
import pandas as pd, hashlib
from scipy.stats import wilcoxon


def main():
    parser = argparse.ArgumentParser(
        description="Verify the nine CV2 folds and external hits."
    )
    parser.add_argument("directory", type=Path, nargs="?", default=Path("data"))
    R = parser.parse_args().directory
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    z = np.load(R / "audit_data.npz")
    sym = z["symbols"]
    man = pd.read_csv(R / "manifest.csv")
    folds = pd.read_csv(R / "folds.csv")
    results = []
    hits = []
    pan = []
    for proto, f in (
        man[["partition", "fold"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        key = f"{proto}_{f}_"
        sp = {
            k[len(key) :]: z[k]
            for k in z.files
            if k.startswith(key) and k != key + "score"
        }
        known = set()
        for role in ["train", "val", "test"]:
            x, y = pairs(sp, role, role != "train")
            sha = hashlib.sha256(np.c_[x, y].astype("<i4").tobytes()).hexdigest()
            assert (
                sha
                == man[
                    (man.partition == proto) & (man.fold == f) & (man.split == role)
                ].iloc[0, -1]
            )
            if role != "test":
                known.update(map(tuple, np.sort(x, axis=1)))
        sc = z[key + "score"]
        met = compute_internal_metrics(y, sc, x[:, 0], x[:, 1], sp["train_pos"])
        b = folds[
            (folds.variant == "SABRE-SL")
            & (folds.protocol == proto)
            & (folds.fold == f)
        ].iloc[0]
        for k in ["AP", "AUROC", "macro_AP", "P10", "cold_AP"]:
            assert abs(met[k] - b[k]) < 0.0001, (k, met[k], b[k])
        for pi in [0.25, 0.05, 0.01, 0.005]:
            w = np.where(y == 1, pi / y.mean(), (1 - pi) / (1 - y.mean()))
            results.append(
                [proto, f, pi, average_precision_score(y, sc, sample_weight=w)]
            )
        if proto != "repeat":
            continue
        for name in ["K562", "Jurkat", "MCF10A", "Desjardins", "Parrish"]:
            k = f"{name}_{f}"
            q, p, t = z[k + "_pairs"].T
            assert not set(map(tuple, np.sort(np.c_[q, p], axis=1))).intersection(known)
            s = z[k + "_scores"]
            for gene in np.unique(q):
                ids = np.flatnonzero(q == gene)
                if len(ids) <= 10:
                    continue
                for rank, i in enumerate(ids[np.lexsort((p[ids], -s[ids]))[:10]], 1):
                    if t[i]:
                        hits.append((name, f, sym[q[i]], sym[p[i]], rank, len(ids)))
            pan.append(pd.DataFrame(dict(panel=name, y=t, score=s)))
    assert len(hits) == 53 and len({tuple(sorted(h[2:4])) for h in hits}) == 49
    assert set(hits) == set(
        pd.read_csv(R / "hits.csv").itertuples(index=False, name=None)
    )
    print("Verified nine folds and 53 directed hits")
    print(
        pd.DataFrame(results, columns=["proto", "fold", "pi", "AP"])
        .groupby("pi")
        .AP.mean()
    )
    for name, g in pd.concat(pan).groupby("panel"):
        print(name, average_precision_score(g.y, g.score), roc_auc_score(g.y, g.score))
    for name, g in folds.groupby("variant"):
        if name == "SABRE-SL":
            continue
        d = (
            folds[folds.variant == "SABRE-SL"].set_index(["protocol", "fold"]).AP
            - g.set_index(["protocol", "fold"]).AP
        )
        print(name, d.mean(), (d > 0).sum(), wilcoxon(d).pvalue)


if __name__ == "__main__":
    main()
