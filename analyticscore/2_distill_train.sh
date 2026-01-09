#!/bin/bash

accelerate launch --main_process_port 29501 --config_file fsdp.yaml \
    2_distill_train.py --model llama-8b --data-name distill_training --epochs 2