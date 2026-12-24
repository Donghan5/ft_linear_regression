# ft_linear_regression

Predicts the price of a car from its mileage with a linear regression trained by gradient descent. Plain Python, no
NumPy; Matplotlib is only used for the optional plots. 42 project.

## Usage

```bash
./create_venv.sh                       # only needed for the plots
source venv/bin/activate

python ft_linear_regression.py data.csv    # train, writes index.csv
python predict.py                          # ask for a mileage, print the price
python precision.py                        # MSE, MAE and R² of the model
```

```text
Enter km (or 'exit' to quit): 50000
Estimated Price: 7411.57
```

Before training, `predict.py` uses `theta0 = theta1 = 0`, so every price is 0.

| Training option | Effect |
|---|---|
| `-l RATE` | Learning rate, greater than 0 and at most 1 (default 0.1) |
| `-pe` | Print the error during training |
| `-ps` | Save a plot of the normalized data (`standardized_values.png`) |
| `-pr` | Save a plot of the data with the regression line (`real_values.png`) |
| `-p` | All three |
| `-h` | Help |

## How it works

The model is a line: `price = theta0 + theta1 * km`. Training looks for the two values with the smallest mean squared
error over the `m` cars:

1. Both columns are scaled to 0..1. Otherwise mileages in the hundred thousands would make the steps explode.
2. Starting from 0, both values are moved against their gradient at the same time:

   ```text
   theta0 -= rate * 1/m * Σ (estimate(x) - y)
   theta1 -= rate * 1/m * Σ (estimate(x) - y) * x
   ```

3. Training stops when a step changes the error by less than `1e-7`.
4. The line is converted back to km and price, and saved.

| File | Content |
|---|---|
| `linear_model.py` | The formula, reading the data, saving and loading the model |
| `ft_linear_regression.py` | Training and plots |
| `predict.py` | Prediction |
| `precision.py` | Quality of the model |

`index.csv` in this repository is the model trained on `data.csv`; delete it to start untrained.
