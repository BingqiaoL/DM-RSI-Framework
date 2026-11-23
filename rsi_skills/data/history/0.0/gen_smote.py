"""C1 = SMOTE and M1 = Borderline-SMOTE-1 on address features (own implementation of the imbalanced-learn
algorithms: imblearn is not installed on the cluster or the Mac, and installing packages needs approval).

Space: log1p(features), standardised. New point = A + lam * (B - A), lam ~ U(0, 1), A an illicit seed and B one of
its k = 5 nearest illicit neighbours (both from train_sub40k), decoded with expm1 and repaired (featurize.repair).
  C1: A uniform over all illicit training rows.
  M1: A uniform over the DANGER illicit rows: m = 10 nearest neighbours among all training rows, of which at least
      m/2 but fewer than m are licit (Han et al. 2005). Falls back to ADASYN weights if there are < 50 danger rows.
Records failing qc.check after repair are dropped and regenerated (counted in the stats).
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

import qc
from featurize import from_vector, make_row, repair, to_matrix


def generate(rows, names, n, method, seed=0, k=5, m=10, arm="C1"):
    rng = np.random.default_rng(seed)
    y = np.array([r["meta"]["y"] for r in rows])
    X = to_matrix(rows, names)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    ill = np.where(y == 1)[0]
    nn_ill = NearestNeighbors(n_neighbors=k + 1).fit(Z[ill])
    nb_ill = nn_ill.kneighbors(Z[ill], return_distance=False)[:, 1:]          # neighbours within the illicit set
    stats = {"method": method, "n_illicit_train": int(len(ill))}
    if method == "smote":
        w = np.ones(len(ill))
    else:
        nn_all = NearestNeighbors(n_neighbors=m + 1).fit(Z)
        nb_all = nn_all.kneighbors(Z[ill], return_distance=False)[:, 1:]
        n_lic = (y[nb_all] == 0).sum(1)
        danger = (n_lic >= m / 2) & (n_lic < m)
        stats.update(n_danger=int(danger.sum()), n_noise=int((n_lic == m).sum()), n_safe=int((n_lic < m / 2).sum()))
        if danger.sum() >= 50:
            w = danger.astype(float)
            stats["variant"] = "borderline-smote-1"
        else:
            w = n_lic / m
            stats["variant"] = "adasyn-weights (too few danger rows)"
    w = w / w.sum()
    out, tries, fails = [], 0, {}
    while len(out) < n:
        tries += 1
        if tries > 20 * n:
            raise RuntimeError("too many QC failures")
        a = rng.choice(len(ill), p=w)
        b = nb_ill[a, rng.integers(k)]
        lam = rng.random()
        z = Z[ill[a]] + lam * (Z[ill[b]] - Z[ill[a]])
        f = repair(from_vector(z * sd + mu, names))
        bad = qc.check(f, names)
        if bad:
            for x in bad:
                fails[x] = fails.get(x, 0) + 1
            continue
        i = len(out)
        row = make_row(rows[ill[a]], f, 1, f"syn_{arm}_{i:05d}")
        out.append((row, {"id": row["id"], "arm": arm, "seed_id": rows[ill[a]]["id"],
                          "partner_id": rows[ill[b]]["id"], "lam": float(lam)}))
    stats.update(n=n, tries=tries, qc_fail_counts=fails)
    return [r for r, _ in out], [p for _, p in out], stats
