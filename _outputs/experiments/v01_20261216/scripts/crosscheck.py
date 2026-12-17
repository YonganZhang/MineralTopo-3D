"""OpenPNM check of extracted conductances and independent SNOW2 topology check."""

import json

import numpy as np
import openpnm as op
from scipy import sparse
from screen import DX, OUT, WD, N


def stokes(net, g, ins, outs):
    fluid = op.phase.Phase(network=net)
    fluid["throat.hydraulic_conductance"] = g
    algo = op.algorithms.StokesFlow(network=net, phase=fluid)
    algo.set_value_BC(pores=ins, values=1)
    algo.set_value_BC(pores=outs, values=0)
    algo.run(solver=op.solvers.ScipySpsolve())
    qin = algo.rate(pores=ins).item()
    qout = algo.rate(pores=outs).item()
    assert qin > 0 and abs((qin + qout) / qin) < 1e-6
    return qin


def main():
    rows = np.loadtxt(OUT / "conductance.csv", delimiter=",", skiprows=1)
    nodes = np.loadtxt(WD / "net_node1.dat", skiprows=1, usecols=[1, 2, 3])
    net = op.network.Network(
        coords=np.vstack(([0, 0, 0], [N * DX, 0, 0], nodes)),
        conns=rows[:, 1:3].astype(int),
    )
    G = stokes(net, rows[:, 3], [0], [1])
    print("OpenPNM G", G, flush=True)
    np.testing.assert_allclose(G, rows[0, 4], rtol=1e-7)
    import porespy as ps

    ps.settings.tqdm["disable"] = True
    mask = np.fromfile(WD / "net.raw", "u1").reshape((N,) * 3) == 0
    snow = ps.networks.snow2(
        phases=mask.transpose(2, 1, 0).astype(int),
        voxel_size=DX,
        boundary_width=[3, 0, 0],
        parallel_kw=None,
    )
    pn = op.io.network_from_porespy(snow.network)
    print("SNOW2", pn.Np, pn.Nt, pn.labels(), flush=True)
    left, right = pn.pores("xmin"), pn.pores("xmax")
    _, lab = sparse.csgraph.connected_components(
        pn.create_adjacency_matrix(), directed=False
    )
    spanning = np.intersect1d(lab[left], lab[right])
    assert len(spanning) > 0
    remove = np.flatnonzero(~np.isin(lab, spanning))
    if len(remove):
        op.topotools.trim(network=pn, pores=remove)
    # Tube approximation for a separate flow smoke test only.
    r = pn["throat.inscribed_diameter"] / 2
    L = pn["throat.direct_length"]
    assert np.min(L) > 0 and np.min(r) > 0
    g = np.pi * r**4 / (8 * 0.001 * L)
    Q = stokes(pn, g, pn.pores("xmin"), pn.pores("xmax"))
    log = {
        "openpnm": op.__version__,
        "porespy": ps.__version__,
        "pnextract_openpnm_G": G,
        "pnextract_openpnm_k": G * 0.001 / (N * DX),
        "snow_pores": pn.Np,
        "snow_throats": pn.Nt,
        "snow_trim": len(remove),
        "snow_tube_G": Q,
        "snow_tube_k": Q * 0.001 / (N * DX),
    }
    print(log)
    (OUT / "crosscheck.json").write_text(json.dumps(log, default=int, indent=2) + "\n")


if __name__ == "__main__":
    main()
