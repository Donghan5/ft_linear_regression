import csv
import sys
import os.path
import matplotlib.pyplot as plt

class linear_regression:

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

	"""
		Method to open and validate the input file.
	"""
	def open_file(self):
		if (len(sys.argv) != 2):
			sys.exit("Error: Invalid number of arguments.")
		else:
			self.file_name = sys.argv[1]
		
		if (len(self.file_name) < 1):
			sys.exit("Error: Invalid file name. File name is too short.")

	"""
		Method to read data from the CSV file.
	"""
	def get_data(self):
		self.size = {0, 0}
		self.value = []

		if (os.path.isfile(self.file_name) == False):
			sys.exit("Error: File {:} does not exist.".format(self.file_name))

		if (os.access(self.file_name, os.R_OK) == False):
			sys.exit("Error: File {:} cannot be read.".format(self.file_name))
		
		with open(self.file_name, 'r') as csv_file:
			try:
				dict_val = csv.reader(csv_file, delimiter=",")
				for row in dict_val:
					self.value.append(row)
			except:
				sys.exit("Error: File {:} cannot be read.".format(csv_file))
	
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
	
	"""	Method to compute the gradients for theta0 and theta1.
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