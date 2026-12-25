# Gradient Descent From Scratch

Gradient descent written by hand in NumPy. There is no optimiser from any library here: the
gradient, the update rule and the stopping rule are all written out, so the algorithm can be read
line by line. Two problems are used to show what the learning rate actually controls.

## Part 1: the bowl

The function is

```
f(x, y) = (x - 3)^2 + 2(y + 1)^2
```

a convex bowl whose minimum is at (3, -1). Starting from the point (-2, 2.5), the same algorithm
runs for 60 steps at four learning rates:

| learning rate | final point | final f(x, y) |
|---|---|---|
| 0.01 | (1.512, -0.698) | 2.396 |
| 0.10 | (3.000, -1.000) | 0.000 |
| 0.45 | (3.000, -1.000) | 0.000 |
| 0.90 | diverged after 14 steps | - |

Each step moves against the gradient, scaled by the learning rate. At 0.01 the direction is right
but the steps are tiny, so after 60 steps the point is still far from the minimum. At 0.1 and 0.45
it lands on the minimum exactly. At 0.9 each step lands further past the minimum than the last one,
so the values grow instead of shrinking and the run diverges.

## Part 2: linear regression with the same algorithm

The same loop then fits a line `y = w*x + b` to noisy data generated from `2.4*x - 0.7`. The
gradients of the mean squared error are written out by hand and there is no closed-form shortcut in
the training loop.

| learning rate | raw features | after standardising x |
|---|---|---|
| 0.01 | w = 2.353, b = -0.630 | w = 2.347, b = -0.630 |
| 0.10 | w = 2.353, b = -0.631 | w = 2.353, b = -0.631 |
| 0.50 | diverged | w = 2.353, b = -0.631 |
| closed form | w = 2.353, b = -0.631 | - |

On the raw features a learning rate of 0.5 diverges, and that divergence is not a bug: the input
runs from -3 to 3, so a step in the gradient moves the line a long way, and at 0.5 every step is
bigger than the one before it. Standardising the input first puts the same rate back in the stable
range, and it converges to the same weights the closed-form least-squares solution gives. This is
the reason feature scaling exists.

## Figures

### Learning rate: the path and the loss

![Gradient descent paths and loss per step](figures/01_learning_rate.png)

Left: the contour lines of the bowl with the path taken at each learning rate, and the true minimum
marked with a star. Right: the value of the function at every step, on a log scale, so a factor of
ten thousand is visible.

### Linear regression against the closed form

![Learned line and training loss](figures/02_linear_regression.png)

Left: the data, the line the true process used, the line gradient descent learned, and the line the
closed form gives, all on top of each other. Right: the training loss falling over the 300 epochs.

## Files

```
gradient_descent_from_scratch.py   the whole project, one file
requirements.txt                   numpy and matplotlib
figures/                           the two figures above
```

## How to run

```
pip install -r requirements.txt
python gradient_descent_from_scratch.py
```

The script prints every result shown above and writes both figures into `figures/`. It needs no
arguments and no data files; the data is generated in the script with a fixed seed, so the numbers
reproduce exactly.
