# Linear Regression from Scratch
This project is a from-scratch implementation of a simple Linear Regression model from scratch. Not using any high-level machine learning libraries(nor numpy, pandas).

The goal is to build a deep, foundational understanding of how Linear Regression works by manually implementing the core components: the prediction formula, the loss function, and the gradient descent optimization algorithm.
------------------------------------------------------------------------------------------------------------------------------------------------------------------
## Installation

This project uses a Python virtual environment to manage dependencies. A helper script is provided to set everything up.

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd ft_linear_regression
    ```

2.  **Run the setup script:**
    ```bash
    ./create_venv.sh
    ```
    This script will:
    - Create a virtual environment named `venv`.
    - Activate it.
    - Install the required dependencies from `requirements.txt`.

    *Note: You may need to make the script executable first: `chmod +x create_venv.sh`*

3.  **Activate the virtual environment (if not already active):**
    ```bash
    source venv/bin/activate
    ```
------------------------------------------------------------------------------------------------------------------------------------------------------------------
## Usage

### 1. Training the Model

Use `ft_linear_regression.py` to train the linear regression model on your dataset.

**Basic Usage:**
```bash
python ft_linear_regression.py data.csv
```

**Command-line Flags:**

-   `-l <rate>`: Intended to set the learning rate (default 0.1). **Currently broken:** the script exits before training.
-   `-p`: Enable all plots and error printing (Standardized Plot, Real Value Plot, Error Log).
-   `-ps`: Plot the standardized values.
-   `-pr`: Plot the real values with the regression line.
-   `-pe`: Print the Mean Squared Error (MSE) during training.
-   `-h`: Intended to show help. **Currently has no effect.**

**Outputs:**
-   `index.csv`: Saves the trained model parameters (theta0 and theta1).
-   `real_values.png`: A plot of the original data and the regression line (if plotting is enabled).
-   `standardized_values.png`: A plot of the standardized data (if plotting is enabled).

### 2. Making Predictions

Once the model is trained (i.e., `index.csv` exists), you can use `predict.py` to estimate prices based on mileage.

**Usage:**
```bash
python predict.py
```

The program will prompt you to enter a mileage value. Type `exit` to quit.

**Example:**
```
Enter km (or 'exit' to quit): 50000
Estimated Price: 7411.59
```
If the model hasn't been trained yet, it will use default values (theta0=0, theta1=0).

`python precision.py` reports MSE, MAE and R² of the saved model on `data.csv`.
------------------------------------------------------------------------------------------------------------------------------------------------------------------
## Core Concepts
Linear Regression is a fundamental algorithm used to model the relationship between a dependent variable (y) and one or more independent variables (X). It aims to find the best-fitting straight line that describes the data.

The model is defined by the classic linear equation:

'Formula: y = Wx + b'

y: The predicted output value.

W (Weight): The coefficient or slope of the line. It determines how much the output y changes for a one-unit change in the input x.

x: The input feature.

b (Bias): The y-intercept of the line. It's the value of y when x is zero.

The parameters W and b are what the model learns from the data during the training process.
------------------------------------------------------------------------------------------------------------------------------------------------------------------
## Implementation Steps
The model is trained using the Gradient Descent algorithm, which iteratively adjusts the model's parameters to minimize the error between predictions and actual values.

The implementation is plain Python (no NumPy). Inputs are min-max normalized before training, both parameters are
updated simultaneously, and the result is converted back to the original scale before it is saved.

1.Initialization

Initialize the weight W and bias b. These are typically set to zero or small random values at the start.

2.Training Loop

The model iterates through the training data for a specified number of epochs. In each epoch, the following steps are performed:

2.1 Forward Pass: Calculate Prediction

Calculate the predicted output y_pred for all training samples using the linear formula: y_pred = W * x + b.

2.2 Loss Calculation

Measure the model's error using the Mean Squared Error (MSE) loss function. MSE calculates the average of the squared differences between the predicted values (y_pred) and the true values (y).

2.3 Backward Pass: Calculate Gradients

Calculate the gradients of the MSE loss function with respect to the parameters W and b. The gradients (dW and db) tell us how to change W and b to reduce the loss.

2.4 Parameter Update

Update the weight and bias by moving them in the opposite direction of their gradients, scaled by a learning_rate. This step minimizes the loss.

W  =  W  -  learning_rate * dW

b  =  b  -  learning_rate * db

------------------------------------------------------------------------------------------------------------------------------------------------------------------