#!/bin/sh
# Removes everything this project installed. Your data/ and code are untouched.
cd "$(dirname "$0")" && rm -rf .venv third_party checkpoints .cache && echo "Removed .venv third_party checkpoints .cache"
