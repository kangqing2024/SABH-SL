import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pairs(split, part, orient=False):
    pos, neg = (split[f"{part}_{suffix}"] for suffix in ("pos", "neg"))
    p = np.vstack((pos, neg))
    if orient:
        mask = np.isin(p, split[part + "_cold"])
        if not np.all(mask.sum(1) == 1):
            raise ValueError("Each evaluation pair must have one held-out gene")
        p = np.column_stack((p[mask], p[~mask]))
    return p, np.repeat([1, 0], [len(pos), len(neg)])


def compute_internal_metrics(
    labels, scores, queries, partners, train_pos, n_genes=6375
):
    """Compute overall + low-training-degree (cold partner) ranking metrics."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.int64)
    partners = np.asarray(partners, dtype=np.int64)

    deg = np.bincount(train_pos.ravel(), minlength=n_genes)
    p_deg = deg[partners]

    macro, p10, r10 = [], [], []
    cold_macro, warm_macro = [], []
    cold_rr, cold_top10_hits = [], []

    for gene in np.unique(queries):
        rows = np.flatnonzero(queries == gene)
        y = labels[rows]
        s = scores[rows]
        p = partners[rows]
        d = p_deg[rows]
        if y.min() < y.max():
            macro.append(average_precision_score(y, s))
        order = np.lexsort((p, -s))
        if len(rows) > 10 and y.min() < y.max():
            hits = y[order[:10]].sum()
            p10.append(hits / 10.0)
            r10.append(hits / y.sum())
        # Cold partner subset (deg <= 3) within this query
        c_mask = d <= 3
        if c_mask.any():
            yc, sc = y[c_mask], s[c_mask]
            if yc.min() < yc.max():
                cold_macro.append(average_precision_score(yc, sc))
            # Rank of cold positive partners within the FULL query ranking
            if yc.sum() > 0:
                ranks = np.empty(len(rows), dtype=np.int64)
                ranks[order] = np.arange(1, len(rows) + 1)
                cold_pos_ranks = ranks[c_mask & (y == 1)]
                cold_rr.extend((1.0 / cold_pos_ranks).tolist())
                cold_top10_hits.append(int((cold_pos_ranks <= 10).sum()))
        # Warm partner subset (deg > 3)
        w_mask = d > 3
        if w_mask.any():
            yw, sw = y[w_mask], s[w_mask]
            if yw.min() < yw.max():
                warm_macro.append(average_precision_score(yw, sw))

    c_all = p_deg <= 3
    cold_ap = (
        average_precision_score(labels[c_all], scores[c_all])
        if c_all.any() and labels[c_all].min() < labels[c_all].max()
        else float("nan")
    )
    return {
        "AP": float(average_precision_score(labels, scores)),
        "AUROC": float(roc_auc_score(labels, scores)),
        "macro_AP": float(np.mean(macro)) if macro else float("nan"),
        "P10": float(np.mean(p10)) if p10 else float("nan"),
        "R10": float(np.mean(r10)) if r10 else float("nan"),
        "cold_AP": float(cold_ap),
        "cold_macro_AP": float(np.mean(cold_macro)) if cold_macro else float("nan"),
        "cold_MRR": float(np.mean(cold_rr)) if cold_rr else float("nan"),
        "cold_Hits10_sum": int(np.sum(cold_top10_hits)) if cold_top10_hits else 0,
        "warm_macro_AP": float(np.mean(warm_macro)) if warm_macro else float("nan"),
    }
