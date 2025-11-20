import csv
import sys
import os.path
import matplotlib.pyplot as plt

class linear_regression:

    EPSILON = 0.0000001
    MINUS_EPSILON = -0.0000001

    def __init__(self):
        self.open_file()
        self.get_data()
        self.theta0 = 0.0
        self.theta1 = 0.0
        self.tmp_theta0 = 0.0
        self.tmp_theta1 = 0.0
        self.prev_mse = 0.0
        self.curr_mse = self.mean_squared_error()
        self.delta_mse = self.curr_mse

    def open_file(self):
        if (len(sys.argv) == 1):
            print("Usage: python ft_linear_regression.py data.csv [-l][-flags]")
            sys.exit("Error: Invalid number of arguments.")
        else:
            self.file_name = sys.argv[1]
        
        if (len(self.file_name) < 1):
            sys.exit("Error: Invalid file name. File name is too short.")

    """
        Method to read data from the CSV file.
    """
    def get_data(self):
        self.value = []

        if (os.path.isfile(self.file_name) == False):
            sys.exit("Error: File {:} does not exist.".format(self.file_name))

        if (os.access(self.file_name, os.R_OK) == False):
            sys.exit("Error: File {:} cannot be read.".format(self.file_name))
        
        with open(self.file_name, 'r') as csv_file:
            try:
                dict_val = csv.reader(csv_file, delimiter=",")
                header_skipped = False
                for row in dict_val:
                    if not header_skipped:
                        # Check if header
                        try:
                            float(row[0])
                            float(row[1])
                            header_skipped = True # No header, or header is numbers (unlikely but possible)
                        except ValueError:
                            header_skipped = True
                            continue # Skip header
                    
                    if len(row) == 2:
                        self.value.append([float(row[0]), float(row[1])])
            except Exception as e:
                sys.exit("Error: File {:} cannot be read. {}".format(self.file_name, e))
    
    def print_values(self):
        for row in self.value:
            print(row, end="\t")
            print("")
    
    def estimatePrice(self, mileage):
        return (self.theta0 + (self.theta1 * float(mileage)))
    
    """
        Method to calculate the Mean Squared Error.
        Mean squared error: 1/m * Σ(estimatePrice(x(i)) - y(i))^2
    """
    def mean_squared_error(self):
        if not self.value:
            return 0.0
        mse = 0.0
        m = len(self.value) # number of training examples
    
        for row in self.value:
            error = (self.estimatePrice(row[0]) - float(row[1]))
            mse += (error * error)
        return (mse / m)
    
    """ Method to compute the gradients for theta0 and theta1.
        Gradient for theta0: (learning_rate / m) * Σ(estimatePrice(x(i)) - y(i))
        Gradient for theta1: (learning_rate / m) * Σ((estimatePrice(x(i)) - y(i)) * x(i))
    """
    def gradient_descent_theta0(self):
        if not self.value:
            return 0.0
        m = len(self.value)
        sum_errors = 0.0
        for row in self.value:
            sum_errors += (self.estimatePrice(row[0]) - float(row[1]))
        
        return (self.learning_rate * (sum_errors / m))
    
    def gradient_descent_theta1(self):
        if not self.value:
            return 0.0
        m = len(self.value)
        sum_errors = 0.0
        for row in self.value:
            sum_errors += ((self.estimatePrice(row[0]) - float(row[1])) * float(row[0]))
        return (self.learning_rate * (sum_errors / m))
    
    def set_min_max(self):
        # Initialize with extreme opposite values to find min/max correctly
        self.min_x = float('inf')
        self.max_x = float('-inf')
        self.min_y = float('inf')
        self.max_y = float('-inf')

        for row in self.value:
            val_x = float(row[0])
            val_y = float(row[1])
            
            if (val_x < self.min_x): self.min_x = val_x
            if (val_x > self.max_x): self.max_x = val_x
            if (val_y < self.min_y): self.min_y = val_y
            if (val_y > self.max_y): self.max_y = val_y

    """Method to standardize the data."""
    def standardize(self):
        self.set_min_max()
        range_x = self.max_x - self.min_x if self.max_x != self.min_x else 1.0
        range_y = self.max_y - self.min_y if self.max_y != self.min_y else 1.0
        
        for row in self.value:
            row[0] = (float(row[0]) - self.min_x) / range_x
            row[1] = (float(row[1]) - self.min_y) / range_y

    def plot_value(self):
        # Use slicing [:] to create a copy
        tmp_val = self.value[:]

        tmp_theta0 = self.tmp_theta0
        tmp_theta1 = self.tmp_theta1

        # Use current trained thetas for plotting
        self.tmp_theta0 = self.theta0
        self.tmp_theta1 = self.theta1

        print("Min Y: {}, Max Y: {}".format(self.min_y, self.max_y))
        tmp = list(zip(*tmp_val))
        tmp = [list(tmp[0]), list(tmp[1])]

        plot_val = [[], []]

        # Restore values for plotting (Denormalization logic for data points)
        # x_real = x_norm * range_x + min_x
        for i in tmp[0]:
            val = (i * (self.max_x - self.min_x)) + self.min_x
            plot_val[0].append(val)

        # y_real = y_norm * range_y + min_y
        for i in tmp[1]:
            val = (i * (self.max_y - self.min_y)) + self.min_y
            plot_val[1].append(val)
        
        # Plot Real Values
        plt.title('Real values')
        plt.xlabel('Mileage')
        plt.ylabel('Price')
        plt.plot(plot_val[0], plot_val[1], 'ro', label='Data points') 
        
        plt.plot([self.min_x, self.max_x], 
                 [self.estimatePrice(self.min_x), self.estimatePrice(self.max_x)],
                 label='Regression Line')
        
        # Adjust Axis for better visibility
        margin_x = abs(self.max_x * 0.1)
        margin_y = abs(self.max_y * 0.1)
        plt.axis([self.min_x - margin_x, self.max_x + margin_x, 
                  self.min_y - margin_y, self.max_y + margin_y])
        
        plt.legend()
        plt.savefig('real_values.png')
        
        # Restore temp thetas if needed (though not strictly necessary at end of program)
        self.tmp_theta0 = tmp_theta0
        self.tmp_theta1 = tmp_theta1
        
    def plot_standardized_value(self):
        # Use slicing [:] to copy
        tmp_val = self.value[:]
        
        tmp = list(zip(*tmp_val))
        tmp = [list(tmp[0]), list(tmp[1])]
        
        plt.title('Standardized values')
        plt.xlabel('Mileage (Normalized)')
        plt.ylabel('Price (Normalized)')
        plt.plot(tmp[0], tmp[1], 'ro')
        plt.savefig('standardized_values.png')

    def save_thetas(self):
        try:
            f = open("index.csv", "w")
            f.write("%f, %f\n" % (self.theta0, self.theta1))
            f.close()
            print("Thetas saved to index.csv")
        except Exception as e:
            print("Error saving thetas: ", e)

    def train_model(self, learning_rate, print_error):
        self.learning_rate = learning_rate

        self.standardize()
        
        iter_count = 0
        max_iter = 1000000 

        while (abs(self.delta_mse) > self.EPSILON) and (iter_count < max_iter):
            
            grad0 = self.gradient_descent_theta0()
            grad1 = self.gradient_descent_theta1()

            self.tmp_theta0 -= grad0
            self.tmp_theta1 -= grad1
            
            # Commit updates
            self.theta0 = self.tmp_theta0
            self.theta1 = self.tmp_theta1
            
            self.prev_mse = self.curr_mse
            self.curr_mse = self.mean_squared_error()
            
            if (print_error == 1 and iter_count % 100 == 0): # Print every 100 iters to reduce spam
                print("Iter: %d, Cost: %.6f" % (iter_count, self.curr_mse))
            
            self.delta_mse = self.curr_mse - self.prev_mse
            iter_count += 1
        
        print("Training finished after {} iterations.".format(iter_count))
        
        range_x = self.max_x - self.min_x
        range_y = self.max_y - self.min_y
        
        self.theta1 = (self.theta1 * range_y) / range_x
        
        self.theta0 = (self.theta0 * range_y) - (self.theta1 * self.min_x) + self.min_y
        
        self.save_thetas()

flags = {"plot_standardized_value": 0, "plot_real_value": 0, "print_error": 0, "help": 0}
learning_rate = 0.0

for i, arg in enumerate(sys.argv):
    if arg == "-p":
        flags["plot_standardized_value"] = 1
        flags["plot_real_value"] = 1
        flags["print_error"] = 1
    elif arg == "-ps":
        flags["plot_standardized_value"] = 1
    elif arg == "-pr":
        flags["plot_real_value"] = 1
    elif arg == "-pe":
        flags["print_error"] = 1
    elif arg == "-l":
        if i + 1 < len(sys.argv):
            try:
                learning_rate = float(sys.argv[i + 1])
            except ValueError:
                print("Error: Invalid learning rate.")
            sys.exit(1)
    elif arg == "-h":
        flags["help"]

epsilon = 0.0000000001
if (learning_rate <= epsilon or learning_rate > 1):
    if learning_rate == 0.0:
        print("Using default learning rate 0.1")
        learning_rate = 0.1
    else:
        print("Warning: Learning rate out of bounds. Resetting to 0.1.")
        learning_rate = 0.1

data = linear_regression()

if (flags["print_error"] == 1):
    data.train_model(learning_rate, 1)
else:
    data.train_model(learning_rate, 0)  

if (flags["plot_standardized_value"] == 1):
    data.plot_standardized_value()

if (flags["plot_real_value"] == 1):
    data.plot_value()

if (flags["help"] == 1):
	print("Usage: python ft_linear_regression.py data.csv [-l][-flags]")
	print("[-p]: print all, plot_standarized_value, plot_value, print error")
	print("[-ps]: print plot standarized value")
	print("[-pr]: print plot real value")
	print("[-pe]: print error")
	print("[-l]: define learning rate, if not define, it will set to 0.1 as default")