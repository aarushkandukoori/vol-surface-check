#!/bin/sh
set -e
python download.py
python fit.py
python holdout.py
python figures.py
