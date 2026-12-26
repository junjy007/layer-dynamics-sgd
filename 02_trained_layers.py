"""Noise on each layer of a trained eight-layer network (Fig. 2; Corollaries 3.2 and 3.3).

A tanh network with eight weight matrices is trained by SGD on y = T x + noise. One layer l at a time is
then perturbed by +-eta xi, where xi is a sample of the minibatch noise of that layer, or isotropic
Gaussian noise with the same Frobenius norm. The change of the gain A_l is averaged over the two signs.

    A_l = (1/r_l) sum_{i <= r_l} log s_i(W_l) + E_x mean_k log phi'(z_{l,k})

r_l is the number of singular values above 0.1 s_1 when weight decay is used, and the full rank otherwise.

Networks:
  narrow   hidden widths 200, 170, 144, 123, 104, 89, 75, no weight decay       (Fig. 2A)
  equal    seven hidden layers of width 128, weight decay 0.001 (or 0.01)       (Fig. 2B)

Run: python 02_trained_layers.py          both networks, 30,000 steps; writes results/02_trained_layers.png
     python 02_trained_layers.py --net narrow --steps 5000000      training length of the paper
"""
import argparse
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

D_IN, D_OUT, ETA, BATCH, CLIP = 256, 64, 0.1, 128, 18.0
WIDTHS = {"narrow": [D_IN, 200, 170, 144, 123, 104, 89, 75, D_OUT],
          "equal": [D_IN] + [128] * 7 + [D_OUT]}
TEACHER = torch.tensor(0.5 * np.random.default_rng(987654321).standard_normal((D_OUT, D_IN)))


def init(widths, seed):
    gen = torch.Generator().manual_seed((seed * 100003 + 8 * 911 + 17) % 2 ** 31)
    scale = np.ones(8)
    scale[1:7] = np.geomspace(0.45, 1.35, 6)
    Ws = []
    for l in range(8):
        std = (1.1 * scale[l] / widths[l]) ** 0.5
        Ws.append(torch.empty(widths[l + 1], widths[l]).normal_(0.0, std, generator=gen).requires_grad_(True))
    return Ws


def forward(Ws, x):
    """Output, and the input of every layer."""
    inputs = []
    for l, W in enumerate(Ws):
        inputs.append(x)
        x = x @ W.t()
        if l < 7:
            x = torch.tanh(x)
    return x, inputs


def batch(rng, n):
    x = torch.tensor(rng.standard_normal((n, D_IN)))
    return x, x @ TEACHER.t() + 0.05 * torch.tensor(rng.standard_normal((n, D_OUT)))


def gradients(Ws, rng, n):
    x, y = batch(rng, n)
    loss = ((forward(Ws, x)[0] - y) ** 2).mean()
    return loss.item(), torch.autograd.grad(loss, Ws)


def train(widths, wd, steps, seed):
    Ws = init(widths, seed)
    rng = np.random.default_rng(seed * 100003 + 8 * 919 + 23)
    rng.standard_normal((64, D_IN))                           # keeps the random stream of the paper's runs
    for _ in range(steps):
        _, g = gradients(Ws, rng, BATCH)
        norm = torch.sqrt(sum((x ** 2).sum() for x in g)).item()
        s = min(1.0, CLIP / norm)
        with torch.no_grad():
            for W, x in zip(Ws, g):
                W -= ETA * (s * x + wd * W)
    return Ws


def measure(Ws, wd, step, seed, samples):
    """Rows: layers 1 to 7. Columns: r_l, share of the input outside the row space, normalized change of A_l
    for minibatch noise and its std err, the same for isotropic noise. The change is divided by the mean
    squared norm of the perturbation."""
    rng = np.random.default_rng(10 ** 6 + seed * 1000 + step % 997)
    gen = torch.Generator().manual_seed(step + seed + 1)
    mean, losses = [torch.zeros_like(W) for W in Ws], []
    for _ in range(400):                                      # full gradient
        loss, g = gradients(Ws, rng, 1024)
        losses.append(loss)
        for a, b in zip(mean, g):
            a += b / 400
    noise = [[b - a for a, b in zip(mean, gradients(Ws, rng, BATCH)[1])] for _ in range(samples)]
    rows = []
    with torch.no_grad():
        _, inputs = forward(Ws, batch(rng, 2048)[0])
        for l in range(7):
            W, x = Ws[l], inputs[l]
            _, S, Vh = torch.linalg.svd(W, full_matrices=True)
            r = int((S > 0.1 * S[0]).sum()) if wd > 0 else len(S)
            energy = ((x @ Vh.t()) ** 2).mean(0)

            def gain(Q):
                weight = torch.log(torch.linalg.svdvals(Q)[:r]).mean()
                return (weight + torch.log(1 - torch.tanh(x @ Q.t()) ** 2).mean()).item()

            A0, change = gain(W), np.zeros((2, samples))
            for i in range(samples):
                xi = noise[i][l]
                q = torch.randn(xi.shape, generator=gen)
                q *= xi.norm() / q.norm()
                for k, z in enumerate((xi, q)):
                    change[k, i] = (gain(W - ETA * z) + gain(W + ETA * z)) / 2 - A0
            change /= ETA ** 2 * np.mean([(z[l] ** 2).sum().item() for z in noise])
            se = change.std(1) / samples ** 0.5
            rows.append([r, (energy[r:].sum() / energy.sum()).item(),
                         change[0].mean(), se[0], change[1].mean(), se[1]])
    return np.mean(losses), np.array(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", choices=["narrow", "equal", "both"], default="both")
    ap.add_argument("--wd", type=float, default=0.001, help="weight decay of the equal-width network")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--samples", type=int, default=400, help="noise samples per layer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    nets = ["narrow", "equal"] if args.net == "both" else [args.net]
    fig, axes = plt.subplots(2, len(nets), figsize=(3.6 * len(nets), 3.8), sharex=True, squeeze=False)
    for j, net in enumerate(nets):
        wd, t0 = (args.wd if net == "equal" else 0.0), time.time()
        Ws = train(WIDTHS[net], wd, args.steps, args.seed)
        loss, R = measure(Ws, wd, args.steps, args.seed, args.samples)
        print(f"\n{net}, weight decay {wd:g}, {args.steps} steps, loss {loss:.4f}, {time.time() - t0:.0f} s")
        print("layer   r_l  outside |  minibatch  std err |  isotropic  std err")
        for l, r in enumerate(R):
            print("%5d %5d %8.4f | %+10.5f %8.5f | %+10.5f %8.5f" % (l + 1, *r))
        for ax, k, col, name in ((axes[0, j], 4, "#D55E00", "isotropic"), (axes[1, j], 2, "#1F4E8C", "minibatch")):
            ax.bar(range(1, 8), 1e3 * R[:, k], yerr=1e3 * R[:, k + 1], color=col, width=0.6)
            ax.axhline(0, color="0.3", lw=0.8)
            ax.set_ylabel(name + r" $\Delta A_l$ ($10^{-3}$)", fontsize=8)
        axes[0, j].set_title("narrowing widths" if net == "narrow" else f"equal widths, weight decay {wd:g}", fontsize=9)
        axes[1, j].set_xlabel("layer")
    fig.tight_layout()
    fig.savefig("results/02_trained_layers.png", dpi=160)


if __name__ == "__main__":
    main()
