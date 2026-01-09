#!/bin/bash

for dnum in $(seq -w 1 10)
do
    python test_prompting.py --dname asap_${dnum} --n-fewshot 10 --split-name cv1 --emb-model random
done

# for dnum in $(seq -w 1 10)
# do
#     python test_prompting.py --dname asap_${dnum} --split-name cv1 --emb-model gpt
# done
