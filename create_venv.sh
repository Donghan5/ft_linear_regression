#!/bin/bash
# Creates ./venv with the dependencies. Activate it with: source venv/bin/activate
set -e

python3 -m venv venv
venv/bin/pip install -r requirements.txt
