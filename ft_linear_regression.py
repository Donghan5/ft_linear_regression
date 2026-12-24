"""Train the model with gradient descent and save it."""

import argparse

from linear_model import DATA_FILE, MODEL_FILE, estimate_price, load_data, save_model

DEFAULT_LEARNING_RATE = 0.1
MAX_ITERATIONS = 1_000_000
MIN_IMPROVEMENT = 1e-7      # stop when the error changes less than this
REPORT_INTERVAL = 100


def learning_rate(text):
    rate = float(text)
    if not 0 < rate <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return rate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DATA_FILE,
                        help="CSV file with km,price rows (default: %(default)s)")
    parser.add_argument("-l", dest="learning_rate", type=learning_rate, metavar="RATE",
                        default=DEFAULT_LEARNING_RATE, help="learning rate (default: %(default)s)")
    parser.add_argument("-pe", dest="print_error", action="store_true",
                        help="print the error during training")
    parser.add_argument("-ps", dest="plot_normalized", action="store_true",
                        help="plot the normalized data")
    parser.add_argument("-pr", dest="plot_real", action="store_true",
                        help="plot the data with the regression line")
    parser.add_argument("-p", dest="everything", action="store_true",
                        help="same as -pe -ps -pr")
    args = parser.parse_args()
    if args.everything:
        args.print_error = args.plot_normalized = args.plot_real = True
    return args


def normalize(values):
    """Scale the values to the range 0..1. Return them with their minimum and range."""
    low = min(values)
    span = (max(values) - low) or 1.0
    return [(value - low) / span for value in values], low, span


def mean_squared_error(xs, ys, theta0, theta1):
    return sum((estimate_price(x, theta0, theta1) - y) ** 2 for x, y in zip(xs, ys)) / len(xs)


def gradients(xs, ys, theta0, theta1):
    """Partial derivatives of half the mean squared error."""
    errors = [estimate_price(x, theta0, theta1) - y for x, y in zip(xs, ys)]
    gradient0 = sum(errors) / len(xs)
    gradient1 = sum(error * x for error, x in zip(errors, xs)) / len(xs)
    return gradient0, gradient1


def gradient_descent(xs, ys, rate, print_error):
    theta0 = theta1 = 0.0
    error = mean_squared_error(xs, ys, theta0, theta1)
    for iteration in range(MAX_ITERATIONS):
        gradient0, gradient1 = gradients(xs, ys, theta0, theta1)
        theta0 -= rate * gradient0
        theta1 -= rate * gradient1
        previous_error, error = error, mean_squared_error(xs, ys, theta0, theta1)
        if print_error and iteration % REPORT_INTERVAL == 0:
            print(f"Iteration {iteration}: error {error:.6f}")
        if abs(error - previous_error) <= MIN_IMPROVEMENT:
            break
    print(f"Training finished after {iteration + 1} iterations.")
    return theta0, theta1


def train(kms, prices, rate, print_error=False):
    """Fit the line to normalized data, then express it in km and price."""
    xs, min_km, km_range = normalize(kms)
    ys, min_price, price_range = normalize(prices)
    theta0, theta1 = gradient_descent(xs, ys, rate, print_error)
    slope = theta1 * price_range / km_range
    return theta0 * price_range + min_price - slope * min_km, slope


def plot_normalized(kms, prices):
    import matplotlib.pyplot as plt

    plt.figure()
    plt.title("Normalized values")
    plt.xlabel("Mileage (normalized)")
    plt.ylabel("Price (normalized)")
    plt.plot(normalize(kms)[0], normalize(prices)[0], "ro")
    plt.savefig("standardized_values.png")


def plot_real(kms, prices, theta0, theta1):
    import matplotlib.pyplot as plt

    ends = [min(kms), max(kms)]
    plt.figure()
    plt.title("Real values")
    plt.xlabel("Mileage")
    plt.ylabel("Price")
    plt.plot(kms, prices, "ro", label="Data points")
    plt.plot(ends, [estimate_price(km, theta0, theta1) for km in ends], label="Regression line")
    plt.margins(0.1)
    plt.legend()
    plt.savefig("real_values.png")


def main():
    args = parse_args()
    kms, prices = load_data(args.data)
    theta0, theta1 = train(kms, prices, args.learning_rate, args.print_error)
    save_model(theta0, theta1)
    print(f"Model saved to {MODEL_FILE}: price = {theta0:.2f} + {theta1:.6f} * km")
    if args.plot_normalized:
        plot_normalized(kms, prices)
    if args.plot_real:
        plot_real(kms, prices, theta0, theta1)


if __name__ == "__main__":
    main()
