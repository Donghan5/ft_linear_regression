"""Measure how well the trained model fits the data."""

import sys

from linear_model import DATA_FILE, estimate_price, load_data, load_model


def main():
    model = load_model()
    if model is None:
        sys.exit("Error: the model is not trained yet. Run ft_linear_regression.py first.")
    kms, prices = load_data(DATA_FILE)
    count = len(kms)
    mean_price = sum(prices) / count
    errors = [estimate_price(km, *model) - price for km, price in zip(kms, prices)]

    squared_error = sum(error ** 2 for error in errors)
    # R2 compares the model with always answering the mean price.
    squared_error_of_mean = sum((price - mean_price) ** 2 for price in prices)
    print(f"MSE (mean squared error):  {squared_error / count:.2f}")
    print(f"MAE (mean absolute error): {sum(map(abs, errors)) / count:.2f}")
    if squared_error_of_mean > 0:
        print(f"R2 (1 is a perfect fit):   {1 - squared_error / squared_error_of_mean:.4f}")
    else:
        print("R2 is not defined: all prices are equal.")


if __name__ == "__main__":
    main()
