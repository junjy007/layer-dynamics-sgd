"""Steady state of SGD on a small network (Fig. 3; Theorems 3.4 and 3.5).

The network is tanh with widths 8, 4, 2, 1 (42 parameters), 512 examples from a noisy teacher network, and
squared loss with weight decay 0.02. The minimum theta*, the Hessian H and the covariance C of the
per-example gradients are computed exactly. Many replicas of SGD then run in the steady state around theta*.

  mean     E[A_l] - A_l(theta*) against the step size, compared with Theorem 3.4              (Fig. 3A)
  area     signed area swept by (A_p, A_q) per step, compared with Theorem 3.5(a)             (Fig. 3C)
  commute  the noise covariance is replaced. Its part that does not commute with H is
           scaled by k = 1, 0.5, 0, -0.45. By Theorem 3.5(b) the rotation is linear in k      (Fig. 3D)

Run: python 03_steady_state.py            all three; writes results/03_mean.png, 03_area.png, 03_commute.png
     python 03_steady_state.py --only commute --replicas 1024 --steps 24000
"""
import argparse
import os
import time
import numpy as np
import torch
from torch.func import grad, hessian, vmap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

SHAPES = [(4, 8), (2, 4), (1, 2)]
SIZES = [a * b for a, b in SHAPES]
DIM, N, WD = sum(SIZES), 512, 0.02
PAIRS = [(0, 1), (0, 2), (1, 2)]


# ---------------------------------------------------------------- the network at its minimum
def unflatten(t):
    """Split a parameter vector, or a batch of them, into the three weight matrices."""
    return [w.reshape(*t.shape[:-1], *s) for w, s in zip(t.split(SIZES, -1), SHAPES)]


def net(t, x):
    W = unflatten(t)
    return (W[2] @ torch.tanh(W[1] @ torch.tanh(W[0] @ x)))[0]


def make_problem():
    torch.manual_seed(0)
    X = torch.randn(N, 8)
    teacher = torch.cat([1.5 * torch.linalg.qr(torch.randn(b, a))[0].T.reshape(-1) for a, b in SHAPES[:2]]
                        + [torch.tensor([2.0, -2.0])])
    Y = vmap(lambda x: net(teacher, x))(X) + 0.5 * torch.randn(N)
    return X, Y, teacher


def example_loss(t, x, y):
    return 0.5 * (net(t, x) - y) ** 2 + 0.5 * WD * t @ t


def gains(theta, X):
    """A_1, A_2, A_3 for a batch of parameter vectors, shape (R, 3). Layer 3 is linear."""
    W, h, out = unflatten(theta), X.expand(len(theta), N, 8), []
    for l in range(3):
        a = 0.5 * torch.logdet(W[l] @ W[l].transpose(1, 2)) / W[l].shape[1]
        if l < 2:
            h = torch.tanh(h @ W[l].transpose(1, 2))
            a = a + torch.log1p(-h * h).mean((1, 2))
        out.append(a)
    return torch.stack(out, 1)


def local_quantities():
    """theta*, H, C, the gradients and Hessians of A_l, and b = grad tr(H(theta) S) with S fixed."""
    X, Y, t = make_problem()
    path = "cache/minimum.npy"
    if os.path.exists(path):
        t = torch.tensor(np.load(path))
    else:
        print("finding the minimum by gradient descent (60,000 steps)", flush=True)
        for _ in range(60000):
            t = t - 0.1 * (batch_gradient(t[None], X[None], Y[None])[0])
        os.makedirs("cache", exist_ok=True)
        np.save(path, t.numpy())
    L = lambda s: vmap(example_loss, (None, 0, 0))(s, X, Y).mean()
    A = lambda s: gains(s[None], X)[0]
    H = hessian(L)(t)
    g = vmap(grad(example_loss), (None, 0, 0))(t, X, Y)
    C = (g - g.mean(0)).T @ (g - g.mean(0)) / N
    S = solve_lyapunov(H, C)
    q = dict(X=X, Y=Y, star=t, H=H, C=C, A0=A(t), dA=torch.func.jacrev(A)(t), HA=hessian(A)(t),
             b=grad(lambda s: (hessian(L)(s) * S).sum())(t))
    lam = torch.linalg.eigvalsh(H)
    print("|grad L| = %.1e, eigenvalues of H from %.4f to %.4f, |HC - CH| / |HC| = %.3f"
          % (grad(L)(t).norm(), lam[0], lam[-1], (H @ C - C @ H).norm() / (H @ C).norm()))
    return q


def solve_lyapunov(H, M):
    """S with H S + S H = M."""
    lam, V = torch.linalg.eigh(H)
    return V @ ((V.T @ M @ V) / (lam[:, None] + lam[None, :])) @ V.T


# ---------------------------------------------------------------- predictions
def predict_mean(q, eta, B):
    """Theorem 3.4: (eta / 2B) (tr(Hess A_l S) - <grad A_l, H^{-1} b>)."""
    S = solve_lyapunov(q["H"], q["C"])
    return eta / (2 * B) * ((q["HA"] * S).sum((1, 2)) - q["dA"] @ torch.linalg.solve(q["H"], q["b"]))


def predict_area(q, Cn, eta, B):
    """Theorem 3.5(a), per step of SGD: eta <grad A_p, Q grad A_q>, Q = (eta / 2B) (H S - S H)."""
    S = solve_lyapunov(q["H"], Cn)
    M = q["dA"] @ (eta / (2 * B) * (q["H"] @ S - S @ q["H"])) @ q["dA"].T
    return eta * torch.stack([M[p, r] for p, r in PAIRS])


def scaled_covariance(q, k):
    """The part of C that commutes with H (its diagonal in the eigenbasis of H) plus k times the rest."""
    _, V = torch.linalg.eigh(q["H"])
    commuting = V @ torch.diag(torch.diagonal(V.T @ q["C"] @ V)) @ V.T
    return commuting + k * (q["C"] - commuting)


# ---------------------------------------------------------------- SGD
def batch_gradient(theta, x, y):
    """Gradient of the mean loss for a batch of parameter vectors; x has shape (R, B, 8), y (R, B)."""
    W = unflatten(theta)
    h1 = torch.tanh(x @ W[0].transpose(1, 2))
    h2 = torch.tanh(h1 @ W[1].transpose(1, 2))
    e = (h2 @ W[2].transpose(1, 2)) - y[..., None]
    d2 = e @ W[2] * (1 - h2 ** 2)
    d1 = d2 @ W[1] * (1 - h1 ** 2)
    g = [d1.transpose(1, 2) @ x, d2.transpose(1, 2) @ h1, e.transpose(1, 2) @ h2]
    return torch.cat([v.flatten(1) for v in g], 1) / x.shape[1] + WD * theta


def simulate(q, eta, B, R, T, Cn=None, every=1, seed=1, burn=1.0):
    """R replicas of SGD, T steps after a burn-in of burn / (eta lambda_min) steps.
    Cn = None: minibatches of B examples. Otherwise: full gradient plus N(0, Cn / B).
    Returns per replica the mean of A_l - A_l(theta*) and, if every = 1, the signed area per step of each pair."""
    gen = torch.Generator().manual_seed(seed)
    X, Y, H = q["X"], q["Y"], q["H"]
    root = lambda M: (lambda w, U: U * w.clamp_min(0).sqrt())(*torch.linalg.eigh((M + M.T) / 2))
    Sigma = eta / B * solve_lyapunov(H, q["C"] if Cn is None else Cn)
    theta = q["star"] + torch.randn(R, DIM, generator=gen) @ root(Sigma).T
    noise_root = None if Cn is None else root(Cn / B)
    X_all, Y_all = X.expand(R, N, 8), Y.expand(R, N)

    def step(theta):
        if Cn is None:
            idx = torch.randint(0, N, (R, B), generator=gen)
            return theta - eta * batch_gradient(theta, X[idx], Y[idx])
        xi = torch.randn(R, DIM, generator=gen) @ noise_root.T
        return theta - eta * (batch_gradient(theta, X_all, Y_all) + xi)

    for _ in range(int(burn / (eta * torch.linalg.eigvalsh(H)[0]))):
        theta = step(theta)
    total, area, count = torch.zeros(R, 3), torch.zeros(R, 3), 0
    prev = gains(theta, X) - q["A0"]
    for i in range(T):
        theta = step(theta)
        if (i + 1) % every:
            continue
        cur = gains(theta, X) - q["A0"]
        total += cur
        count += 1
        for j, (p, r) in enumerate(PAIRS):
            area[:, j] += 0.5 * (prev[:, p] * cur[:, r] - prev[:, r] * cur[:, p])
        prev = cur
    return total / count, area / count


def stats(v):
    return v.mean(0).numpy(), (v.std(0) / len(v) ** 0.5).numpy()


# ---------------------------------------------------------------- the three experiments
def run_mean(q, args, ax):
    print("\nTheorem 3.4: E[A_l] - A_l(theta*), |B| = 4\n%6s %5s %11s %9s %11s %7s" % ("eta", "layer", "measured", "std err", "predicted", "ratio"))
    etas, out = (0.04, 0.02, 0.01), []
    for eta in etas:
        m, se = stats(simulate(q, eta, 4, 128, int(1200 / eta), every=10, burn=0.5)[0])
        pred = predict_mean(q, eta, 4).numpy()
        out.append(m)
        for l in (0, 1):
            print("%6g %5d %+11.3e %9.1e %+11.3e %7.3f" % (eta, l + 1, m[l], se[l], pred[l], m[l] / pred[l]), flush=True)
    for l, col in ((0, "#12305A"), (1, "#6F9BD1")):
        ax.plot([0, 0.042], [0, 0.042 / etas[-1] * predict_mean(q, etas[-1], 4)[l]], color=col, lw=1.2)
        ax.plot(etas, [m[l] for m in out], "o", color=col, label=f"layer {l + 1}")
    ax.set(xlabel=r"step size $\eta$", ylabel=r"E$[A_l] - A_l(\theta^*)$", title="mean gain (lines: theorem)")
    ax.legend(frameon=False, fontsize=8)


def run_area(q, args, ax):
    eta, Bs, out = 0.04, (4, 16, 64), []
    print("\nTheorem 3.5(a): signed area per step, minibatch noise, eta = 0.04\n%4s %6s %11s %9s %11s %7s" % ("|B|", "pair", "measured", "std err", "predicted", "ratio"))
    for B in Bs:
        m, se = stats(simulate(q, eta, B, args.replicas, args.steps)[1])
        pred = predict_area(q, q["C"], eta, B).numpy()
        out.append((m / pred, se / abs(pred)))
        for j, (p, r) in enumerate(PAIRS):
            print("%4d (%d, %d) %+11.3e %9.1e %+11.3e %7.3f" % (B, p + 1, r + 1, m[j], se[j], pred[j], m[j] / pred[j]), flush=True)
    ax.axhline(1, color="0.4", lw=1.2)
    for j, (col, mk) in enumerate((("#3B0F4F", "o"), ("#C77BC0", "s"), ("#7B2A83", "D"))):
        ax.errorbar([eta / B for B in Bs], [o[0][j] for o in out], [o[1][j] for o in out], fmt=mk, color=col,
                    label="layers (%d, %d)" % (PAIRS[j][0] + 1, PAIRS[j][1] + 1))
    ax.set(xscale="log", xlabel=r"$\eta / |B|$", ylabel="measured / predicted area", title="rotation rate (line: theorem)")
    ax.legend(frameon=False, fontsize=8)


def run_commute(q, args, ax):
    eta, B, ks, out = 0.04, 256, (1.0, 0.5, 0.0, -0.45), []
    print("\nTheorem 3.5(b): layers (2, 3), the non-commuting part of the noise covariance scaled by k, eta = 0.04, |B| = 256")
    print("%6s %11s %9s %11s" % ("k", "measured", "std err", "predicted"))
    for k in ks:
        Cn = scaled_covariance(q, k)
        m, se = stats(simulate(q, eta, B, args.replicas, args.steps, Cn=Cn)[1])
        out.append((m[2], se[2]))
        print("%6g %+11.3e %9.1e %+11.3e" % (k, m[2], se[2], predict_area(q, Cn, eta, B)[2]), flush=True)
    slope = predict_area(q, q["C"], eta, B)[2].item()
    ax.axhline(0, color="0.85", lw=0.8)
    ax.axvline(0, color="0.85", lw=0.8)
    ax.plot([-0.6, 1.1], [-0.6 * slope, 1.1 * slope], color="0.4", lw=1.2)
    ax.errorbar(ks, [o[0] for o in out], [o[1] for o in out], fmt="o", color="#7B2A83")
    ax.set(xlabel="non-commuting part, scaled by k", ylabel="signed area per step", title="layers (2, 3) (line: theorem)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["mean", "area", "commute"])
    ap.add_argument("--replicas", type=int, default=512, help="replicas in area and commute")
    ap.add_argument("--steps", type=int, default=4000, help="measured steps in area and commute")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    q, t0 = local_quantities(), time.time()
    todo = [args.only] if args.only else ["mean", "area", "commute"]
    for name in todo:
        fig, ax = plt.subplots(figsize=(3.7, 3.1))
        {"mean": run_mean, "area": run_area, "commute": run_commute}[name](q, args, ax)
        fig.tight_layout()
        fig.savefig(f"results/03_{name}.png", dpi=160)
        print("%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
