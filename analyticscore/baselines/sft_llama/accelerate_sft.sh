# iterate over asap_01 asap_02, ...
for i in {1..10}
do
    dname=asap_$(printf "%02d" $i)
    echo $dname
    accelerate launch --main_process_port 29502 --config_file multi.yaml \
        accelerate_sft.py --model llama-8b-instruct --lora --quantize \
        --train-batch-size 4  --eval-batch-size 4 --epochs 20 --dname $dname \
        --overwrite
    accelerate launch --main_process_port 29502 --config_file multi.yaml \
        accelerate_sft.py --model llama-8b --lora --quantize \
        --train-batch-size 4  --eval-batch-size 4 --epochs 20 --dname $dname \
        --overwrite
    accelerate launch --main_process_port 29502 --config_file multi.yaml \
        accelerate_sft.py --model llama-8b --lora --quantize \
        --train-batch-size 8  --eval-batch-size 8 --epochs 20 --dname $dname \
        --overwrite --include-rubric
done