import os

ROOT_DIR=os.path.dirname(__file__)
DATA_DIR=os.path.join(ROOT_DIR, 'data')
FEATURIZED_DIR=os.path.join(ROOT_DIR, 'featurized')
COMP_DIR=os.path.join(ROOT_DIR, 'comp')
FEWSHOT_DIR=os.path.join(ROOT_DIR, 'fewshot')
OUT_DIR=os.path.join(ROOT_DIR, 'out')
PREPROCESSED_DIR=os.path.join(ROOT_DIR, 'preprocessed')
DISTILL_DIR=os.path.join(ROOT_DIR, 'distillation')

WANDB_ENTITY='[WANDB_ENTITY]'
WANDB_PROJECT='analyticscore'