#!/bin/bash

echo -e "Creating python virtual environment..."
python3 -m venv venv

echo -e "Activating python virtual environment..."
source venv/bin/activate

echo -e "Installing requirements"
pip install -r requirements.txt