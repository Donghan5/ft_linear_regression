"""Ask for a mileage and estimate the price."""

from linear_model import estimate_price, load_model


def main():
    model = load_model()
    if model is None:
        print("Warning: the model is not trained yet, every price will be 0.")
        model = (0.0, 0.0)
    while True:
        try:
            answer = input("Enter km (or 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if answer.lower() == "exit":
            break
        try:
            km = float(answer)
        except ValueError:
            print("Error: please enter a valid number.")
            continue
        if not 0 <= km < float("inf"):
            print("Error: km must be zero or more.")
            continue
        print(f"Estimated Price: {estimate_price(km, *model):.2f}")


if __name__ == "__main__":
    main()
