"""
Distilling the featurizer (Section 3.2 in the paper)

This script distills the LLM featurizer into open source using the training 
data generated with the `analyticscore/2_distill_get_training_data.py` script.
"""
import os
import pandas as pd
import argparse
import json
import torch
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from torch.distributed.fsdp import FullStateDictConfig, FullOptimStateDictConfig

from analyticscore.const import DISTILL_DIR

from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from datasets import Dataset
from accelerate import Accelerator
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

MODEL_NAME = {
    'llama-8b': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
    'llama-70b': 'meta-llama/Llama-3.3-70B-Instruct',
}

def get_dataset(args, tokenizer):
    data_dir = os.path.join(DISTILL_DIR, 'data', args.data_name)
    with open(os.path.join(data_dir, 'samples.json')) as f:
        samples = json.load(f)

    if isinstance(samples, dict):
        idxs = []
        for info_list in samples.values():
            for info in info_list:
                idxs.append(info['idx'])
    else: # samples is a list
        idxs = [info['idx'] for info in samples]

    data_rows = []
    for idx in idxs:
        path = os.path.join(data_dir, f'{idx:05d}', 'out.json')
        with open(path) as f:
            item_list = json.load(f)

        for item in item_list:
            data_rows.append({
                'context': item['context'],
                'prompt': item['prompt'],
                'output': json.dumps(item['output'], indent=4)
            })
    df = pd.DataFrame(data_rows)
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    dataset = Dataset.from_pandas(df)

    def _tokenize_rows(row):
        conv_list = [[
            {'role': 'system', 'content': row['context'][i]},
            {'role': 'user', 'content': row['prompt'][i]},
            {'role': 'assistant', 'content': row['output'][i]}
        ] for i in range(len(row['context']))]

        result = tokenizer.apply_chat_template(
            conv_list,
            tokenize=True,
            truncation=True,
            padding='max_length',
            max_length=args.max_length,
            return_dict=True
        )
        result['labels'] = result['input_ids']
        return result

    tokenized_dataset = dataset.map(
        _tokenize_rows,
        batched=True,
        remove_columns=['context', 'prompt', 'output']
    )
    tokenized_dataset.set_format('torch')
    return tokenized_dataset

def main(args):
    out_dir = os.path.join(DISTILL_DIR, 'out', f'{args.data_name}-{args.model}')
    # fsdp_plugin = FullyShardedDataParallelPlugin(
    #     state_dict_config=FullStateDictConfig(offload_to_cpu=False, rank0_only=False),
    #     optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=False, rank0_only=False),
    # )
    # accelerator = Accelerator(fsdp_plugin=fsdp_plugin)
    accelerator = Accelerator()
    print(accelerator.state)
    # fsdp config

    model_name = MODEL_NAME[args.model]
    print('loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    print('loading dataset...')
    dataset = get_dataset(args, tokenizer)

    print('loading model...')
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type = 'nf4', # information theoretically optimal dtype for normally distributed weights
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant = True, # quantize quantized weights 
        bnb_4bit_quant_storage=torch.float32
    )

    lora_config = LoraConfig(
        r = args.lora_r, # the dimension of the low-rank matrices
        lora_alpha = args.lora_alpha, # scaling factor for LoRA activations vs pre-trained weight activations
        target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        lora_dropout = args.lora_dropout, # dropout probability of the LoRA layers
        bias = 'none', # wether to train bias weights, set to 'none' for attention layers
        task_type = 'CAUSAL_LM' # the task type of the model
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        torch_dtype=torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=out_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy='no',
        save_strategy='epoch',
        logging_steps=args.logging_steps,
        seed=args.seed,
        fsdp="full_shard auto_wrap" if not args.no_fsdp else '',
    )
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer)

    class CustomTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            for name, param in model.named_parameters():
                print(f'Layer: {name}, Device: {param.device}')
            return super().training_step(model, inputs, num_items_in_batch)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=collate_fn,
    )

    trainer.train()

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--data-name', type=str, required=True)
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--save-steps', type=int, default=500)
    parser.add_argument('--logging-steps', type=int, default=50)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=8)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--max-length', type=int, default=630)
    parser.add_argument('--no-fsdp', action='store_true', help='Disable FSDP')
    args = parser.parse_args()

    main(args)