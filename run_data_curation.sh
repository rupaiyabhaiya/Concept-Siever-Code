#!/bin/bash

## Data Generation and labelling
python gendata2.py --version "celeb"
python label_data.py --version "celeb"