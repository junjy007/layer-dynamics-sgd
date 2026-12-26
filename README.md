# Layer Dynamics in the Steady State of SGD

Minimal code for the paper *Layer Dynamics in the Steady State of SGD*.

## What the paper shows

The gain $`A_l`$ of a layer is its average log amplification of the
input. It can be measured from the singular values of the weights and
the activation derivatives.

- **Minibatch noise lowers the gain, and isotropic noise of the same
  size raises it.** The gradient of one example is a rank-one matrix in
  the span of the layer input, so minibatch noise does not leave the
  directions that the layer already uses.
- **In the steady state, the gains of different layers turn around each
  other in cycles.** The rate is set by the commutator $`HC - CH`$ of
  the Hessian $`H`$ and the covariance $`C`$ of the gradient noise. No
  turning occurs when they commute.

## Scripts

Each script is self-contained and runs on a CPU.

| Script | Paper | Content | Time |
|---|---|---|---|
| `01_single_layer.py` | Fig. 1 | One layer under minibatch and isotropic noise, against the second-order prediction | 1 min |
| `02_trained_layers.py` | Fig. 2 | The same two kinds of noise on each layer of a trained eight-layer network | 3 min |
| `03_steady_state.py` | Fig. 3 | A small network in the steady state: mean gain, rotation rate, and the test with noise that commutes with $`H`$ | 15 min |

```bash
pip install -r requirements.txt
python 01_single_layer.py
python 02_trained_layers.py
python 03_steady_state.py
```

Each script prints a table and writes a figure to `results/`. The times
are from a laptop with an Apple M-series processor.

## Results

**One layer.** Points are measured and lines are predicted. For tanh, the
two kinds of noise have opposite effects until about half of the input
energy lies outside the row space of $`W`$.

![single layer](results/01_single_layer.png)

**Each layer of a trained network.** In both networks, isotropic noise
raises the gain of every layer. Minibatch noise lowers it in layers 2 to 7. A large part of
the input of layer 1 is outside the row space of $`W_1`$, and there the
minibatch noise raises the gain.

![trained layers](results/02_trained_layers.png)

**Steady state.** Left: the mean gain approaches the prediction of
Theorem 3.4 as the step size decreases. Middle: the area swept by the
gains of two layers approaches the prediction of Theorem 3.5(a) as
$`\eta / |B|`$ decreases. Right: the part of the noise covariance that
does not commute with $`H`$ is scaled by $`k`$. The rotation vanishes at
$`k = 0`$ and reverses for negative $`k`$, as in Theorem 3.5(b).

<p>
  <img src="results/03_mean.png" width="32%" alt="mean gain">
  <img src="results/03_area.png" width="32%" alt="rotation rate">
  <img src="results/03_commute.png" width="32%" alt="commuting noise">
</p>

## Settings that differ from the paper

The defaults are shorter than the runs in the paper.

- `02_trained_layers.py` trains for 30,000 steps. The paper trains for up
  to 5,000,000 steps, and the signs do not change after 30,000. Use
  `--steps` for longer runs.
- `03_steady_state.py` uses fewer replicas and steps in the area
  measurements, and the commutator test uses $`|B| = 256`$. The paper uses
  $`|B| = 4`$ and extrapolates to $`\eta \to 0`$. Use `--replicas` and
  `--steps` for smaller errors.

## License

MIT
