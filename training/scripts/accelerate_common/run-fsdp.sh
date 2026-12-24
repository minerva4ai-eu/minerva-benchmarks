#!/bin/bash


##################################################
###            Setup Environment               ###
##################################################
module purge
if [ ! -z "$LOAD_MODULES" ]; then
    eval "$LOAD_MODULES"
fi
source scripts/shared/runtime_environment.sh
training_activate_runtime_environment

export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF-expandable_segments:True}"
# RAM-efficient FSDP loading (opt-in, set FSDP_LOW_HOST_RAM_LOADING=1 in the
# framework/machine env, e.g. framework/*-rocm1010.yaml): non-main ranks load the
# model on the meta device instead of duplicating the full weights in host RAM
# (16 GiB for an 8B bf16 model per rank). Needed on MI300A (unified HBM).
if [[ "${FSDP_LOW_HOST_RAM_LOADING:-0}" == "1" ]]; then
    export ACCELERATE_USE_FSDP=1
    export FSDP_CPU_RAM_EFFICIENT_LOADING=1
fi

echo "EXECUTION_MODE: $EXECUTION_MODE"
runtime_prefix="$(training_build_runtime_prefix)"
echo "runtime prefix: $runtime_prefix"
echo yaml_path=$1

NUM_PROCS=$((SLURM_STEP_NUM_NODES * SLURM_GPUS_ON_NODE))

gpu_plots_monitor_command="${runtime_prefix:+$runtime_prefix} python -m scripts.shared.gpu_plots"

# --max_comm_comp_overlap is on by default; set FSDP_MAX_COMM_COMP_OVERLAP=0 in the
# framework/machine env to disable it. Note: the flag currently turns FSDP2 backward prefetch
# off (see wrap_fsdp); left on everywhere, Adastra included, to match the other sites.
OVERLAP_FLAG=""
if [[ "${FSDP_MAX_COMM_COMP_OVERLAP:-1}" == "1" ]]; then
    OVERLAP_FLAG="--max_comm_comp_overlap"
fi

train_command="${runtime_prefix:+$runtime_prefix} accelerate launch \
    --multi-gpu \
    --machine_rank $SLURM_NODEID \
    --rdzv_backend c10d \
    --main_process_ip $HEAD_NODE \
    --main_process_port $HEAD_PORT \
    --num_processes $NUM_PROCS \
    --num_machines $SLURM_STEP_NUM_NODES \
       $TRAIN_MODULE --yaml $1 $OVERLAP_FLAG --dataloader_num_workers ${DATALOADER_NUM_WORKERS:-4}"

echo "ENABLE_COMPILE: $ENABLE_COMPILE"
if [[ $ENABLE_COMPILE == "True" || $ENABLE_COMPILE == "true" ]]; then
    echo "Compile enabled!"
    train_command="$train_command --enable_compile"
fi

prepare_train_command="${runtime_prefix:+$runtime_prefix} python -m scripts.shared.prepare --yaml $1"

echo "NODE_RANK: {$NODE_RANK}"
echo "NNODES: {$NNODES}"
echo "NUM_PROCS: {$NUM_PROCS}"
echo "HEAD_NODE: {$HEAD_NODE}"
echo "HEAD_PORT: {$HEAD_PORT}"
echo "train_command: {$train_command}"
echo "prepare_train_command: {$prepare_train_command}"


echo "######################################"
echo "#       Running preparation stage    #"
echo "######################################"
    
$prepare_train_command

echo "######################################"
echo "#     Running Accelerate-FSDP train  #"
echo "######################################"

# Start monitoring in background
$gpu_plots_monitor_command &
monitor_pid=$!

# Optional: give the monitor time to initialize
sleep 5

# Each repeat is a fresh process; a failed repeat does not stop the next ones
exit_code=0
for (( repeatid=0; repeatid<${REPEATS:-1}; repeatid++ )); do
    echo "Running repeatid: $repeatid"
    REPEAT_ID=$repeatid $train_command || {
        rc=$?
        echo "repeat $repeatid failed with exit code $rc"
        exit_code=$rc
    }
done

# Wait for the monitor to clean up and exit
kill -SIGTERM "$monitor_pid"
wait "$monitor_pid"

echo "FSDP Job Completed."
exit "$exit_code"
