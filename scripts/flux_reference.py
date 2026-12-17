"""Compare problematic water solves against the Dirichlet energy of the same active edge graph."""

import csv
import io
import json

import numpy as np
from flux import BUILD, OUT, simulation
from scipy import sparse
from scipy.sparse.linalg import spsolve


def direct(edges):
    assert edges[:, 2].min() >= 0
    edges = edges[edges[:, 2] > 0]
    i, j = edges[:, :2].astype(int).T
    g = edges[:, 2]
    assert g.min() > 0
    n = max(i.max(), j.max()) + 1
    A = sparse.csr_matrix((g, (i, j)), shape=(n, n))
    A = A + A.T
    _, label = sparse.csgraph.connected_components(A)
    assert label[0] == label[1]
    nodes = np.flatnonzero((label == label[0]) & (np.arange(n) > 1))
    assert len(nodes) + 2 == np.unique(np.r_[i, j]).size
    L = sparse.csgraph.laplacian(A).tocsr()
    B = L[nodes][:, nodes]
    # Reciprocal loadings. Energy avoids subtracting a pressure nearly equal to the inlet.
    yields = []
    for boundary in [0, 1]:
        p = np.zeros(n)
        p[boundary] = 1
        p[nodes] = spsolve(B, -L[nodes, boundary].toarray().ravel())
        yields.append(g @ ((p[i] - p[j]) ** 2))
    return {
        "n": len(nodes),
        "g_min": g.min(),
        "g_max": g.max(),
        "q_energy": yields[0],
        "q_reverse": yields[1],
    }


def reference(key, cap):
    wd = BUILD / "flux0" / key
    if not (wd / "edges.tsv").exists():
        simulation(key, 0)
    slabs = (wd / "edges.tsv").read_text().split("# ")[1:]
    path = BUILD / f"flux{cap}" / key
    f = np.loadtxt(path / "flux.tsv")
    idx = np.argmax(f[:, 2])
    assert len(slabs) == len(f)
    state, rows = slabs[idx].split("\n", 1)
    solution = direct(np.loadtxt(io.StringIO(rows)))
    assert np.isclose(solution["q_energy"], solution["q_reverse"], rtol=1e-5, atol=0)
    (OUT / f"{key}-{cap or 20}-graph.tsv").write_text(rows)
    check = {}
    for sub in [0, 100, 300]:
        folder = BUILD / f"flux{sub}" / key
        actual = np.loadtxt(folder / "amg.tsv")[idx]
        assert abs(float(state) - actual[0]) < 1e-10 and actual[1] == solution["n"]
        qi, qo, err = np.loadtxt(folder / "flux.tsv")[idx]
        check[sub or 20] = {
            "q_in": qi,
            "q_out": qo,
            "percent": 100 * err,
            "amg_residual": actual[3],
            "qmean_error_pct": 100 * abs((qi + qo) / 2 / solution["q_energy"] - 1),
        }
    return dict(
        run=key,
        step=int(idx),
        sw=float(state),
        kr_energy=solution["q_energy"] / f[0, 1],
        **solution,
        iterations=check,
    )


def evaluate_limits():
    audit = []
    failed = []
    for cap in (0, 100, 300):
        chunks = []
        for path in sorted((BUILD / f"flux{cap}").glob("*/flux.tsv")):
            q = np.loadtxt(path)
            kr = q[:, :2].max(axis=1) / q[0, 1]
            chunks.append(np.column_stack([kr, q[:, 2]]))
            if cap == 100:
                bad = np.flatnonzero(q[:, 2] > 0.01)
                if not bad.size:
                    continue
                key = path.parent.name
                graphs = (
                    (BUILD / "flux0" / key / "edges.tsv").read_text().split("# ")[1:]
                )
                assert len(graphs) == len(q)
                for idx in bad:
                    sw, rows = graphs[idx].split("\n", 1)
                    ref = direct(np.loadtxt(io.StringIO(rows)))
                    relative = abs(ref["q_energy"] / ref["q_reverse"] - 1.0)
                    assert relative < 1.0e-5
                    failed.append(
                        dict(
                            run=key,
                            step=idx,
                            sw=sw,
                            percent=100 * q[idx, 2],
                            qin=q[idx, 0],
                            qout=q[idx, 1],
                            **ref,
                            reciprocal_relerr=relative,
                            outlet_relerr=abs(q[idx, 1] / ref["q_energy"] - 1),
                        )
                    )
        assert len(chunks) == 63
        k, err = np.vstack(chunks).T
        ok = (err <= 0.01) & (k >= 1e-6)
        audit.append(
            {
                "maxiter": cap or 20,
                "n": len(err),
                "over10": int(sum(err > 0.1)),
                "over1": int(sum(err > 0.01)),
                "accepted": int(ok.sum()),
                "max_pct_accepted": 100 * err[ok].max(),
                "max_proxy_over10": k[err > 0.1].max(),
            }
        )
    for name, rows in [("fallback", failed), ("limits", audit)]:
        with (OUT / f"{name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    data = [reference("weak_original", 0), reference("mixed_18", 300)]
    print(json.dumps(data, indent=2))
    (OUT / "reference.json").write_text(json.dumps(data, indent=2) + "\n")
    evaluate_limits()
