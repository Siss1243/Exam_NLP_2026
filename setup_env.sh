#!/bin/bash

# Creates a virtual environment and installs project dependencies.
#
# Usage:
#   bash setup_env.sh

#PATHS
# Get the directory of the Bash script
scriptDir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Define the virtual environment path
envDir="$scriptDir/env"


#CREATE VIRTUAL ENVIRONMENT
echo "Creating Python virtual environment..."

# Create the environment using Python 3
python3 -m venv "$envDir"

# Activate the virtual environment
source "$envDir/bin/activate"
"$envDir/bin/python" -m pip install --upgrade pip #make pip up to date before installing requirements

# install requirements
echo "Installing project dependencies..."
"$envDir/bin/python" -m pip install -r "$scriptDir/requirements.txt"

# install model
echo "Installing spaCy English model..."
"$envDir/bin/python" -m spacy download en_core_web_sm


#COMPLETE
echo "Done!"