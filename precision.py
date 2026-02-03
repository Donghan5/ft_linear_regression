import os
import csv

def calculate_precision():
    # 0. preset --> theta0 and theta1 (each will be bias and slope)
    theta0, theta1 = 0.0, 0.0
    
    # 1. Load index.csv file which we get from the linear regression model
    try:
        with open('index.csv', 'r') as csv_file:
            reader = csv.reader(csv_file)
            for row in reader:
                try:
                    theta0, theta1 = float(row[0]), float(row[1])
                    break
                except ValueError as e:
                    print("Error: index.csv file is not valid.")
                    return
    except Exception as e:
        print("Error: index.csv not found.")
        return

    # 2. Load data.csv file which we get from the dataset
    mileage, price = [], []
    try:
        with open('data.csv', 'r') as csv_file:
            reader = csv.reader(csv_file)
            for row in reader:
                # detect header file and skip it
                if (row[0].lower() == 'km' and row[1].lower() == 'price'):
                    continue
                try:
                    mileage.append(float(row[0]))
                    price.append(float(row[1]))
                except ValueError as e:
                    print("Error: data.csv file is not valid.")
                    return
    except Exception as e:
        print("Error: data.csv not found.")
        return

    m = len(mileage)
    if m == 0:
        print("Error: No data found in data.csv.")
        return

    # 3. Calculate the precision
    total_error_mse = 0.0
    total_error_mae = 0.0
    total_error_r2_res = 0.0
    total_error_r2_tot = 0.0
    mean_price = sum(price) / m # mean of price (to use in R2)

    # 3.1 MSE, MAE, R2
    for i in range(m):
        prediction = theta0 + (theta1 * mileage[i])
        error = prediction - price[i]
        
        total_error_mse += error ** 2
        total_error_mae += abs(error)
        total_error_r2_res += (price[i] - prediction) ** 2
        total_error_r2_tot += (price[i] - mean_price) ** 2

    mse = total_error_mse / m
    mae = total_error_mae / m

    # Zero defend
    if total_error_r2_tot == 0:
        r2 = 0.0 if total_error_r2_res != 0 else 1.0
    else:
        r2 = 1 - (total_error_r2_res / total_error_r2_tot)
    
    print("-" * 50)
    print("Precision")
    print("-" * 50)
    print(f"MSE: {mse}")
    print(f"MAE: {mae}")
    print(f"R2: {r2}")
    print("-" * 50)

if __name__ == "__main__":
    calculate_precision()
