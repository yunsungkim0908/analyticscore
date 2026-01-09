#!/bin/bash

for i in {01..10}
do
    echo "Processing file $i"
    if [ "$i" = "07" ]; then
        python 2_featurize_responses.py \
        --dname asap_$i \
        --split-name cv1 \
        --rubrics comp_0 comp_1 \
        --temperature 0.7 \
        --first-n 3 \
        --model gpt-4.1-mini \
        --num-parallel 40
    else
        echo "Processing asap_$i"
        python 2_featurize_responses.py \
            --dname asap_$i \
            --split-name cv1 \
            --rubrics comp_0 \
            --temperature 0.7 \
            --first-n 3 \
            --model gpt-4.1-mini \
            --num-parallel 40
    fi
done