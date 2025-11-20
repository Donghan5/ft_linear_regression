import csv
import sys
import os

def predict():
    theta0 = 0.0
    theta1 = 0.0

    if os.path.isfile("index.csv"):
        try:
            with open("index.csv", 'r') as csv_file:
                reader = csv.reader(csv_file)
                for row in reader:
                    theta0 = float(row[0])
                    theta1 = float(row[1])
                    break
        except Exception:
            print("Warning: Could not read index.csv. Using default values (0, 0).")
    else:
        print("Warning: Model not trained yet. Using default values (0, 0).")

    while True:
        user_input = input("Enter mileage (or 'exit' to quit): ")
        if user_input.lower() == 'exit':
            break
            
        try:
            mileage = float(user_input)
            if mileage < 0:
                print("Error: Mileage cannot be negative.")
                continue
                
            price = theta0 + (theta1 * mileage)
            print(f"Estimated Price: {price:.2f}")
            
        except ValueError:
            print("Error: Please enter a valid number.")

if __name__ == "__main__":
    predict()