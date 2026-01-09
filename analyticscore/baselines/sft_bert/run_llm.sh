#!/bin/bash

DEVICE=0
PATIENCE=10
SEED=42

# iterate 01, 02, ..., 10
for dnum in {01..10}
do
    for llm in bert deberta
    do
        save_name="llm_asap${dnum}_${llm}"
        python train.py \
        --dname asap_${dnum} \
        --llm $llm \
        --batch-size 12 \
        --device $DEVICE \
        --save-name $save_name \
        --lr 3e-5 \
        --patience $PATIENCE \
        --seed $SEED \
        --epochs 200
    done
done