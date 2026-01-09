#!/bin/bash

MODEL=$1
CHECKPOINT=$2

for dnum in {01..10}
do
    echo "Processing asap_${dnum}"
    if [ "$dnum" = "07" ]; then
        accelerate launch --config_file multi.yaml --main_process_port 29501 \
            2_distill_featurize_responses.py --model $MODEL \
            --ckpt $CHECKPOINT --dname asap_${dnum} \
            --rubrics comp_0 comp_1 --batch-size 128
    else
        accelerate launch --config_file multi.yaml --main_process_port 29501 \
            2_distill_featurize_responses.py --model $MODEL \
            --ckpt $CHECKPOINT --dname asap_${dnum} \
            --rubrics comp_0 --batch-size 128
    fi
done
