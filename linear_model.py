"""The model shared by all three programs: price = theta0 + theta1 * km."""

import csv
import sys

DATA_FILE = "data.csv"
MODEL_FILE = "index.csv"


def estimate_price(km, theta0, theta1):
    return theta0 + theta1 * km


def load_data(path):
    """Read (km, price) rows. Only the first line may be a header."""
    kms, prices = [], []
    try:
        with open(path, newline="") as file:
            for number, row in enumerate(csv.reader(file), start=1):
                if not row:
                    continue
                try:
                    km, price = map(float, row)
                except ValueError:
                    if number == 1:
                        continue
                    sys.exit(f"Error: {path}, line {number}: expected two numbers.")
                kms.append(km)
                prices.append(price)
    except OSError as error:
        sys.exit(f"Error: cannot read {path}: {error.strerror}.")
    if not kms:
        sys.exit(f"Error: {path} contains no data.")
    return kms, prices


def save_model(theta0, theta1):
    try:
        with open(MODEL_FILE, "w", newline="") as file:
            csv.writer(file).writerow([theta0, theta1])
    except OSError as error:
        sys.exit(f"Error: cannot write {MODEL_FILE}: {error.strerror}.")


def load_model():
    """Return (theta0, theta1), or None if there is no trained model."""
    try:
        with open(MODEL_FILE, newline="") as file:
            theta0, theta1 = map(float, next(csv.reader(file)))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, StopIteration):
        sys.exit(f"Error: {MODEL_FILE} is not a valid model. Train it again.")
    return theta0, theta1
