"""Noise on a single layer (Fig. 1; Theorem 3.1, Corollaries 3.2 and 3.3).

A layer x -> phi(W x), with W of size 4 x 10 and rank 4, is trained on 60 examples whose targets are
constructed so that the full gradient at W is zero. W is perturbed by the noise of SGD (minibatches of 4)
or by isotropic Gaussian noise, and the change of the layer gain

    A(W) = mean_i log s_i(W) + E_x mean_k log phi'(z_k),   z = W x,

is compared with the second-order prediction. The scale c of the input component outside the row space
of W is swept from 0 to 1.

Run: python 01_single_layer.py            writes results/01_single_layer.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.seterr(divide="ignore", over="ignore", invalid="ignore")   # spurious matmul warnings of NumPy on macOS

N_EXAMPLES, BATCH, N_OUT, N_IN, RANK, SEED = 60, 4, 4, 10, 4, 3


def run(act, c, reps):
    g = np.random.default_rng(SEED)
    U = np.linalg.qr(g.standard_normal((N_OUT, N_OUT)))[0]
    V = np.linalg.qr(g.standard_normal((N_IN, N_IN)))[0]
    s = np.linspace(1.6, 0.8, RANK)
    W = U[:, :RANK] * s @ V[:, :RANK].T
    W_pinv = V[:, :RANK] / s @ U[:, :RANK].T

    # inputs: the coordinates outside the row space of W are scaled by c
    a = g.standard_normal((N_EXAMPLES, N_IN)) * 0.6
    a[:, RANK:] *= c
    X = a @ V.T
    Z = X @ W.T
    dphi = 1 - np.tanh(Z) ** 2 if act == "tanh" else (Z > 0) * 1.0

    # residuals e_p, projected so that the full gradient at W is zero
    e = g.standard_normal((N_EXAMPLES, N_OUT))
    for k in range(N_OUT):
        e[:, k] -= X @ (np.linalg.pinv((X * dphi[:, k:k + 1]).T @ X) @ ((dphi[:, k] * e[:, k]) @ X))
    G = np.einsum("pi,pj->pij", -dphi * e, X)                 # per-example gradients, each of rank one

    if act == "tanh":
        log_dphi = lambda z: np.log(1 - np.tanh(z) ** 2)
        kappa = 1 - np.tanh(Z) ** 2                           # -(1/2) (log phi')''
        h = 2e-3
    else:
        log_dphi = lambda z: np.where(z > 0, 0, np.log(1e-3))
        kappa = 0 * Z
        h = abs(Z).min() / 60                                 # small enough that no unit changes its state

    def gain(Q):
        weight = np.log(np.linalg.svd(Q, compute_uv=False)[:, :RANK]).mean(1)
        return weight + log_dphi(np.einsum("pj,tij->tpi", X, Q)).mean((1, 2))

    A0 = gain(W[None])[0]

    def measure(draw):
        """Mean change of A over the two signs of the perturbation, and its standard error."""
        v = [((gain(W + xi) + gain(W - xi)) / 2 - A0).mean() for xi in (draw(1000) for _ in range(reps))]
        return np.mean(v), np.std(v) / reps ** 0.5

    iso = measure(lambda M: h * g.standard_normal((M, N_OUT, N_IN)))
    mb = measure(lambda M: -h * G[g.integers(0, N_EXAMPLES, (M, BATCH))].mean(1))

    iso_pred = ((N_OUT + N_IN - 2 * RANK - 1) / (2 * RANK) * (s ** -2).sum()
                - ((X ** 2).sum(1) * kappa.mean(1)).mean())
    t = np.einsum("ij,pji->p", W_pinv, G)
    raising = (((W_pinv @ G @ (np.eye(N_IN) - W_pinv @ W)) ** 2).sum((1, 2)).mean()
               + (((np.eye(N_OUT) - W @ W_pinv) @ G @ W_pinv) ** 2).sum((1, 2)).mean())
    var_z = np.array([((G @ x) ** 2).mean(0) for x in X])
    mb_pred = (raising - (t ** 2).mean()) / (2 * RANK) - (kappa * var_z).mean()

    share_outside = ((X - X @ (W_pinv @ W).T) ** 2).sum() / (X ** 2).sum()
    return [share_outside, mb[0] / h ** 2 * BATCH, mb[1] / h ** 2 * BATCH, mb_pred,
            iso[0] / h ** 2, iso[1] / h ** 2, iso_pred]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=150, help="number of groups of 1000 noise samples")
    args = ap.parse_args()

    res = {}
    print("change of A, in units of the squared step size")
    print("%-5s %8s | %9s %8s %9s | %9s %8s %9s" % ("act", "outside", "minibatch", "std err", "predicted",
                                                    "isotropic", "std err", "predicted"))
    for act in ("tanh", "relu"):
        res[act] = np.array([run(act, c, args.reps) for c in np.linspace(0, 1, 11)])
        for r in res[act]:
            print("%-5s %8.3f | %+9.4f %8.4f %+9.4f | %+9.4f %8.4f %+9.4f" % (act, *r))

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, j, title in ((axes[0], 1, "minibatch noise"), (axes[1], 4, "isotropic noise")):
        ax.axhline(0, color="0.5", lw=0.8, ls="--")
        for act, col in (("relu", "0.6"), ("tanh", "#1F4E8C")):
            r = res[act]
            ax.plot(r[:, 0], r[:, j + 2], color=col, lw=1.2, label=f"{act}, predicted")
            ax.plot(r[:, 0], r[:, j], "o", mfc="white", mec=col, ms=5, label=f"{act}, measured")
        ax.set_title(title)
        ax.set_xlabel("share of input outside the row space of W")
    axes[0].set_ylabel(r"$\Delta A$ (scaled)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig("results/01_single_layer.png", dpi=160)


if __name__ == "__main__":
    main()
