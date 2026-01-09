#!/bin/bash

for i in {01..10}
do
    echo "Processing asap_$i"
    if [ "$i" != "07" ]; then
        python 1_extract_analytic_components.py \
            --dname asap_$i \
            --split-name cv1 \
            --n-rounds 1 \
            --comps-per-round 15 \
            --temperature 0.7 \
            --model gpt-4.1 \
            --comp-prefix comp \
            --n-fewshot 1000 \
            --seed 42
    else
        python 1_extract_analytic_components.py \
            --dname asap_$i \
            --split-name cv1 \
            --n-rounds 2 \
            --comps-per-round 15 \
            --temperature 0.7 \
            --model gpt-4.1 \
            --comp-prefix comp \
            --n-fewshot 1000 \
            --excerpt-dir preprocessed/excerpt_asap_$i \
            --seed 42
    fi
done