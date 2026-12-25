"""
Gradient Descent, written from scratch in numpy.

Two parts:

  1. Minimising a simple two-variable bowl, where the whole path can be drawn on a contour plot
     and the effect of the learning rate is visible.
  2. Training a linear regression with the same algorithm, and comparing it against the exact
     closed-form solution.

Nothing here uses a library optimiser. The gradient, the update rule and the stopping rule are
all written by hand.

Run:  python gradient_descent_from_scratch.py
"""

from pathlib import Path

import numpy as np

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# save the figures next to this file, wherever it is run from, so they never end up in a
# random folder when the script is started from another working directory
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------------------
# 1. Gradient descent on a bowl
# --------------------------------------------------------------------------------------
def bowl(w):
    """A simple convex function with its minimum at (3, -1)."""
    x, y = w
    return (x - 3.0) ** 2 + 2.0 * (y + 1.0) ** 2


def bowl_gradient(w):
    """The gradient: the derivative of the bowl with respect to each variable."""
    x, y = w
    return np.array([2.0 * (x - 3.0), 4.0 * (y + 1.0)])


def gradient_descent(gradient_fn, start, learning_rate, n_steps):
    """The algorithm itself, in six lines.

    Repeat: take a step in the direction that decreases the function fastest,
    and the size of that step is the learning rate.
    """
    w = np.array(start, dtype=float)
    path = [w.copy()]
    history = [float(bowl(w))]

    for _ in range(n_steps):
        grad = gradient_fn(w)
        w = w - learning_rate * grad
        path.append(w.copy())
        history.append(float(bowl(w)))

        if not np.all(np.isfinite(w)) or np.abs(w).max() > 1e6:
            break          # diverged, stop before the numbers explode

    return np.array(path), np.array(history)


# --------------------------------------------------------------------------------------
# 2. Gradient descent for linear regression
# --------------------------------------------------------------------------------------
def make_regression_data(n=120):
    """One input, one output, plus noise, from a known straight line."""
    x = np.random.uniform(-3, 3, n)
    true_w, true_b = 2.4, -0.7
    y = true_w * x + true_b + np.random.normal(0, 1.2, n)
    return x, y, true_w, true_b


def linear_gradients(w, b, x, y):
    """Mean squared error and its two gradients, for a line y = w*x + b."""
    n = x.size
    predictions = w * x + b
    errors = predictions - y
    mse = float(np.mean(errors ** 2))
    dw = 2.0 * np.mean(errors * x)
    db = 2.0 * np.mean(errors)
    return mse, dw, db


def train_linear_regression(x, y, learning_rate=0.1, epochs=300):
    w, b = 0.0, 0.0
    history = []

    for _ in range(epochs):
        mse, dw, db = linear_gradients(w, b, x, y)
        w -= learning_rate * dw
        b -= learning_rate * db
        history.append(mse)
        if not np.isfinite(w) or abs(w) > 1e6:
            break

    return w, b, np.array(history)


def closed_form(x, y):
    """The exact answer, without any iteration: solve for the slope and intercept directly."""
    design = np.column_stack([x, np.ones_like(x)])
    solution, *_ = np.linalg.lstsq(design, y, rcond=None)
    return solution[0], solution[1]


# --------------------------------------------------------------------------------------
# 3. Run it
# --------------------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("PART 1 - gradient descent on a bowl")
    print("=" * 70)
    print("function: f(x, y) = (x - 3)^2 + 2(y + 1)^2")
    print("minimum is at x = 3, y = -1, where f = 0")
    print()

    runs = {}
    for lr in (0.01, 0.1, 0.45, 0.9):
        path, history = gradient_descent(bowl_gradient, start=(-2.0, 2.5),
                                         learning_rate=lr, n_steps=60)
        runs[lr] = (path, history)
        final = path[-1]
        diverged = not np.all(np.isfinite(final)) or np.abs(final).max() > 1e6
        point = "diverged" if diverged else f"({final[0]:6.3f}, {final[1]:6.3f})"
        value = "diverged" if diverged else f"{history[-1]:.6f}"
        print(f"learning rate {lr:>4}: steps={len(history) - 1:3d}  "
              f"final point={point:>18}  final f={value}")

    print()
    print("small rate  -> correct direction, but slow: after 60 steps it is still far away")
    print("good rate   -> reaches the minimum in a few dozen steps")
    print("large rate  -> overshoots, bounces from side to side, and still arrives")
    print("too large   -> every step is bigger than the last, and it diverges")

    print()
    print("=" * 70)
    print("PART 2 - gradient descent for linear regression")
    print("=" * 70)

    x, y, true_w, true_b = make_regression_data()
    print(f"true line used to generate the data: y = {true_w}*x + {true_b}, plus noise")
    print()

    print("first, on the raw features:")
    for lr in (0.01, 0.1, 0.5):
        w, b, history = train_linear_regression(x, y, learning_rate=lr, epochs=300)
        if not np.isfinite(w) or abs(w) > 1e6:
            print(f"learning rate {lr:>4}:  diverged")
        else:
            print(f"learning rate {lr:>4}:  w = {w:6.3f}   b = {b:6.3f}   final MSE = {history[-1]:.4f}")

    print()
    print("That divergence is not a bug, it is the reason feature scaling exists. The input runs")
    print("from -3 to 3, so one step in the gradient moves the line a long way, and at a learning")
    print("rate of 0.5 each step is bigger than the last. Standardise the input first and the same")
    print("learning rate behaves:")
    print()

    x_mean, x_std = x.mean(), x.std()
    x_scaled = (x - x_mean) / x_std

    for lr in (0.01, 0.1, 0.5):
        w_s, b_s, history = train_linear_regression(x_scaled, y, learning_rate=lr, epochs=300)
        # convert the scaled weights back to the original units so they can be compared
        w = w_s / x_std
        b = b_s - w_s * x_mean / x_std
        print(f"learning rate {lr:>4}:  w = {w:6.3f}   b = {b:6.3f}   final MSE = {history[-1]:.4f}")

    w_cf, b_cf = closed_form(x, y)
    print(f"closed form     :  w = {w_cf:6.3f}   b = {b_cf:6.3f}")
    print()
    print()
    print("The closed form solves the problem exactly in one shot. Gradient descent walks toward the")
    print("same answer, and how close it gets depends on the learning rate and the number of steps.")

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

        grid_x = np.linspace(-3, 6, 300)
        grid_y = np.linspace(-4, 4, 300)
        gx, gy = np.meshgrid(grid_x, grid_y)
        gz = (gx - 3.0) ** 2 + 2.0 * (gy + 1.0) ** 2
        axes[0].contour(gx, gy, gz, levels=np.logspace(-1, 2.4, 18), cmap="Greys", linewidths=0.7)

        colors = {0.01: "#2f4b8b", 0.1: "#2f6f4e", 0.45: "#b5651d", 0.9: "#8b2f4b"}
        for lr, (path, _) in runs.items():
            finite = np.all(np.isfinite(path), axis=1) & (np.abs(path).max(axis=1) < 1e6)
            axes[0].plot(path[finite, 0], path[finite, 1], marker="o", ms=2.2, lw=1.1,
                         color=colors[lr], label=f"lr = {lr}")
        axes[0].plot(3, -1, marker="*", ms=16, color="black", label="true minimum")
        axes[0].set_xlim(-3, 6)
        axes[0].set_ylim(-4, 4)
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].set_title("Gradient descent path on the bowl")
        axes[0].legend(fontsize=8)

        for lr, (_, history) in runs.items():
            axes[1].plot(np.maximum(history, 1e-12), color=colors[lr], lw=1.3, label=f"lr = {lr}")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("step")
        axes[1].set_ylabel("f(x, y)  (log scale)")
        axes[1].set_title("Loss per step, by learning rate")
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "01_learning_rate.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        w_s, b_s, history = train_linear_regression(x_scaled, y, learning_rate=0.1, epochs=300)
        w = w_s / x_std
        b = b_s - w_s * x_mean / x_std

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].scatter(x, y, s=14, color="#2f4b8b", alpha=0.6, label="data")
        xs = np.linspace(x.min(), x.max(), 100)
        axes[0].plot(xs, true_w * xs + true_b, color="black", lw=1.2, ls="--", label="true line")
        axes[0].plot(xs, w * xs + b, color="#b5651d", lw=1.8, label="gradient descent")
        axes[0].plot(xs, w_cf * xs + b_cf, color="#2f6f4e", lw=1.2, ls=":", label="closed form")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].set_title("Line learned by gradient descent")
        axes[0].legend(fontsize=8)

        axes[1].plot(history, color="#b5651d", lw=1.4)
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("mean squared error")
        axes[1].set_title("Training loss")
        axes[1].set_yscale("log")

        fig.tight_layout()
        fig.savefig(FIG_DIR / "02_linear_regression.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        print()
        print(f"figures saved in {FIG_DIR.resolve()}")
    except ImportError:
        print()
        print("matplotlib is not installed, so the figures were skipped.")


if __name__ == "__main__":
    main()
