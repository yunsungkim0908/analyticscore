#!/bin/bash
for i in 07 01 02 03 04 05 06 08 09 10
do
# if i is 07, run with two rubrics
    if [ "$i" = "07" ]; then
        echo "Processing asap_$i"
        python nam.py \
        --dname asap_$i \
        --split-name cv1 \
        --attr-names comp_0 comp_1
    else
        echo "Processing asap_$i"
        python nam.py \
            --dname asap_$i \
            --split-name cv1 \
            --attr-names comp_0
    fi
done