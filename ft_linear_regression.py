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

	def open_file(self):
		if (len(sys.argv) != 2):
			sys.exit("Error: Invalid number of arguments.")
		else:
			self.file_name = sys.argv[1]
		
		if (len(self.file_name) < 1):
			sys.exit("Error: Invalid file name. File name is too short.")

	def get_data(self):
		self.size = {0, 0}
		self.value = []

		if (os.path.isfile(self.file_name) == False):
			sys.exit("Error: File {:} does not exist.".format(self.file_name))