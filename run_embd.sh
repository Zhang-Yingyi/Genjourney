#!/bin/bash
#SBATCH --job-name=yy_job            # 作业名称-请修改为自己任务名字 
# SBATCH --output=./log/output_beauty_%j.txt        # 标准输出文件名 (%j 表示作业ID)-请修改为自己路径
# SBATCH --error=./log/error_beauty_%j.txt          # 标准错误文件名-请修改为自己路径
#SBATCH --cpus-per-task=8             # 每个任务使用的CPU核心数
#SBATCH --mem=100G                      # 申请100GB内存
#SBATCH --time=12:00:00               # 运行时间限制，格式为hh:mm:ss




# python -u run_pretrain.py --data_name Beauty
# export CUDA_VISIBLE_DEVICES=2
###################################
####### step1 gen embedding #######
###################################
# python -u /home/yzhang6375/gen_rec/LETTER/data_process/amazon_text_emb.py \
#  --dataset Beauty \
#  --root /home/yzhang6375/gen_rec/LETTER/data \
#  --plm_name t5 \
#  --plm_checkpoint sentence-t5-base

###################################
######### step2 train rqvae #######
###################################
# python ./RQ-VAE/main.py \
#   --device cuda:2 \
#   --data_path /home/yzhang6375/gen_rec/LETTER/data/Beauty/Beauty.emb-t5-td.npy \
#   --alpha 0.01 \
#   --beta 0.0001 \
#   --ckpt_dir ./RQ-VAE/tiger_checkpoint/ >train_beauty.log

###################################
###### step3 gen semantic id ######
###################################
# python ./RQ-VAE/generate_indices.py\
#     --dataset Beauty \
#     --root_path /home/yzhang6375/gen_rec/LETTER/RQ-VAE/tiger_checkpoint/ \
#     --alpha 1e-1 \
#     --beta 1e-4 \
#     --epoch 10000 \
#     --checkpoint /home/yzhang6375/gen_rec/LETTER/RQ-VAE/tiger_checkpoint/Oct-14-2025_21-50-45/epoch_12999_collision_0.0199_model.pth

# ###################################
# ###### step4 train generative######
# ###################################
# export CUDA_LAUNCH_BLOCKING=1
# export CUDA_VISIBLE_DEVICES=2
# DATASET=Beauty
# OUTPUT_DIR=./ckpt/$DATASET/

# torchrun --nproc_per_node=1 --master_port=2314 ./LETTER-TIGER/finetune.py \
#     --output_dir $OUTPUT_DIR \
#     --dataset $DATASET \
#     --per_device_batch_size 256 \
#     --learning_rate 5e-4 \
#     --epochs 200 \
#     --index_file .index.json \
#     --temperature 1.0

# ###################################
# ######## step5 Evaluation #########
# ###################################
# export CUDA_VISIBLE_DEVICES=2
# DATASET=Beauty
# DATA_PATH=./data
# OUTPUT_DIR=./ckpt/$DATASET/
# RESULTS_FILE=./results/$DATASET/beauty_tiger.json
# CKPT_PATH=./ckpt/$DATASET/

# python ./LETTER-TIGER/test.py \
#     --ckpt_path $CKPT_PATH \
#     --dataset $DATASET \
#     --data_path $DATA_PATH \
#     --results_file $RESULTS_FILE \
#     --test_batch_size 32 \
#     --num_beams 20 \
#     --test_prompt_ids 0 \
#     --index_file .index.json



#######################################################################################################
######################################### Joint Hidden Testing########################################
#######################################################################################################
# export CUDA_VISIBLE_DEVICES=2
# python ./RQ-VAE/generate_indices_rev.py\
#     --dataset Beauty \
#     --root_path ./RQ-VAE/tiger_checkpoint/ \
#     --data_path ./data/Beauty/Beauty.emb-t5-td_rev.npy \
#     --alpha 1e-1 \
#     --beta 1e-4 \
#     --epoch 10000 \
#     --checkpoint ./RQ-VAE/tiger_checkpoint/Oct-14-2025_21-50-45/epoch_12999_collision_0.0199_model.pth





#######################################################################################################
######################################### Re-model with review ########################################
#######################################################################################################

###################################
####### step1 gen embedding #######
###################################

# export CUDA_VISIBLE_DEVICES=0
# python -u ./data_process/amazon_text_emb.py \
#  --dataset Beauty \
#  --root ./data \
#  --plm_name t5 \
#  --plm_checkpoint sentence-t5-base


# export CUDA_VISIBLE_DEVICES=0
# python -u ./data_process/amazon_text_emb_rev.py \
#  --dataset Beauty \
#  --root ./data \
#  --plm_name t5 \
#  --plm_checkpoint sentence-t5-base


###################################
###### step3 gen semantic id ######
###################################
# python ./RQ-VAE/generate_indices.py\
#     --dataset Beauty \
#     --root_path ./RQ-VAE/tiger_checkpoint/ \
#     --alpha 1e-1 \
#     --beta 1e-4 \
#     --epoch 10000 \
#     --checkpoint ./RQ-VAE/tiger_checkpoint/Oct-14-2025_21-50-45/epoch_12999_collision_0.0199_model.pth

# python ./RQ-VAE/generate_indices_rev.py\
#     --dataset Beauty \
#     --root_path ./RQ-VAE/tiger_checkpoint/ \
#     --data_path ./data/Beauty/Beauty.emb-t5-td_rev.npy \
#     --alpha 1e-1 \
#     --beta 1e-4 \
#     --epoch 10000 \
#     --checkpoint ./RQ-VAE/tiger_checkpoint/Oct-14-2025_21-50-45/epoch_12999_collision_0.0199_model.pth

##################################
##### step4 train generative######
##################################
export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=1
DATASET=Beauty
OUTPUT_DIR=./ckpt_rev/$DATASET/

torchrun --nproc_per_node=1 --master_port=2314 ./LETTER-TIGER/finetune_continue.py \
    --output_dir $OUTPUT_DIR \
    --dataset $DATASET \
    --per_device_batch_size 256 \
    --learning_rate 5e-4 \
    --epochs 200 \
    --index_file .index.json \
    --temperature 1.0

#################################
###### step5 Evaluation #########
#################################
export CUDA_VISIBLE_DEVICES=1
DATASET=Beauty
DATA_PATH=./data
OUTPUT_DIR=./ckpt_rev/$DATASET/
RESULTS_FILE=./results/$DATASET/beauty_tiger.json
CKPT_PATH=./ckpt_rev/$DATASET/

python ./LETTER-TIGER/test.py \
    --ckpt_path $CKPT_PATH \
    --dataset $DATASET \
    --data_path $DATA_PATH \
    --results_file $RESULTS_FILE \
    --test_batch_size 32 \
    --num_beams 20 \
    --test_prompt_ids 0 \
    --index_file .index.json

#######################################################################################################
######################################### tmp 测试 ########################################
#######################################################################################################

##################################
####### step5 Evaluation #########
##################################
# export CUDA_VISIBLE_DEVICES=0
# DATASET=Beauty
# DATA_PATH=./data
# OUTPUT_DIR=./ckpt_continue/$DATASET/
# RESULTS_FILE=./results/$DATASET/beauty_tiger.json
# CKPT_PATH=./ckpt_continue/$DATASET/

# python ./LETTER-TIGER/test.py \
#     --ckpt_path $CKPT_PATH \
#     --dataset $DATASET \
#     --data_path $DATA_PATH \
#     --results_file $RESULTS_FILE \
#     --test_batch_size 32 \
#     --num_beams 20 \
#     --test_prompt_ids 0 \
#     --index_file .index.json

#######################################################################################################
######################################### 8合4 ########################################
#######################################################################################################


# ###################################
# ###### step4 train generative######
# ###################################
# export CUDA_LAUNCH_BLOCKING=1
# export CUDA_VISIBLE_DEVICES=0
# DATASET=Beauty
# OUTPUT_DIR=./ckpt_compress/$DATASET/

# torchrun --nproc_per_node=1 --master_port=2314 ./LETTER-TIGER/finetune_continue_compress.py \
#     --output_dir $OUTPUT_DIR \
#     --dataset $DATASET \
#     --per_device_batch_size 256 \
#     --learning_rate 5e-4 \
#     --epochs 200 \
#     --index_file .index.json \
#     --temperature 1.0

# ##################################
# ####### step5 Evaluation #########
# ##################################
# export CUDA_VISIBLE_DEVICES=0
# DATASET=Beauty
# DATA_PATH=./data
# OUTPUT_DIR=./ckpt_compress/$DATASET/
# RESULTS_FILE=./results/$DATASET/beauty_tiger.json
# CKPT_PATH=./ckpt_compress/$DATASET/

# python ./LETTER-TIGER/test_compress.py \
#     --ckpt_path $CKPT_PATH \
#     --dataset $DATASET \
#     --data_path $DATA_PATH \
#     --results_file $RESULTS_FILE \
#     --test_batch_size 32 \
#     --num_beams 20 \
#     --test_prompt_ids 0 \
    # --index_file .index.json