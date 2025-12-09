#!/bin/bash

alphas=(0.0 1.0 1.5 2.0 2.5 3.0 3.5 4.0 5.0 6.0 7.0 8.0 9.0 9.2 9.4 9.6 9.8 10.0 10.125 10.25 10.375 10.5 10.625 10.75 10.875 11.0 11.125 11.25 11.375 11.5 11.75 12.0 12.25 12.5 12.75 13)
quints=(1.0)
# alphas=(30)
ranks=("2")
dorathreshs=(0.000)
num_samples=1

for rank in "${ranks[@]}"; do
  for alpha in "${alphas[@]}"; do
    for quint in "${quints[@]}"; do
      for dorathresh in "${dorathreshs[@]}"; do
        echo "Running with alpha=-$alpha, quint=$quint, rank=$rank, dorathresh=$dorathresh"
        python merge-scripts/transition_vid.py \
        --alpha "$alpha" \
        --quint "$quint" \
        --rank "$rank" \
        --num_samples "$num_samples" \
        --dorathresh1 "$dorathresh"
      done
    done
  done
done

