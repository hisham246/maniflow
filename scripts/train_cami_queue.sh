#!/bin/bash
# Train the 2D ManiFlow policy with CaMI V2, V3 camiF and V3 camiC on lid press, box pivot and board wipe:
# 9 runs, plus a retrain of the box pivot 2D baseline (plain ManiFlow; the LR schedule of pivot1223 broke on resume).
# Two at a time, each pair after the previous one has finished.
#
#   nohup scripts/train_cami_queue.sh >> ~/tiago_data/cami_queue/queue.log 2>&1 &
#
# 1. Waits until Force2Act's scripts/train_cami_v3_queue.sh has finished and nothing else computes on the GPU.
#    WAIT=0 skips the Force2Act check. If that queue is killed before its end, this one keeps waiting for its restart.
# 2. Short check of the same pairs (CHECK_STEPS batches each, real data and network): logs the GPU memory of each pair.
#    CHECK=0 skips it.
# 3. The trainings. Same batch, accumulation, epochs and checkpoints as the 2D baselines.
# Run it again after a crash or reboot: finished runs are skipped, running containers are picked up, the others resume
# from latest.ckpt. A run that fails is resumed up to RETRIES times.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA=$HOME/tiago_data/maniflow_data
STATE=$HOME/tiago_data/cami_queue
F2A=$HOME/hisham/Force2Act
WAIT=${WAIT:-1} CHECK=${CHECK:-1} CHECK_STEPS=${CHECK_STEPS:-40} RETRIES=${RETRIES:-3} WORKERS=${WORKERS:-5}
PAIRS=("lid:v2 lid:v3_camiF" "lid:v3_camiC pivot:v2" "pivot:v3_camiF pivot:v3_camiC" "wipe:v2 wipe:v3_camiF" "wipe:v3_camiC pivot:baseline")
declare -A DIR=([lid]=lid_press [pivot]=box_pivot [wipe]=board_wipe)
declare -A ZARR=([lid]=maniflow_lid_press.zarr [pivot]=maniflow_box_pivot_cal1224.zarr [wipe]=maniflow_board_wipe.zarr)
COMMON="dataloader.batch_size=64 val_dataloader.batch_size=64 training.gradient_accumulate_every=2
        dataloader.num_workers=$WORKERS val_dataloader.num_workers=2
        training.checkpoint_every=50 checkpoint.topk.monitor_key=epoch checkpoint.topk.mode=max checkpoint.topk.k=1000
        +checkpoint.topk_exclude_keys=[optimizer,cami]"

log() { echo "$(date '+%F %T') $*"; }
gpu_apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }

mkdir -p "$STATE"
exec 9> "$STATE/.lock"
flock -n 9 || { log "another train_cami_queue.sh is running"; exit 1; }
sleep() { command sleep "$@" 9>&-; }     # an orphaned sleep must not keep the lock after a kill

f2a_active() { pgrep -f 'train_cami_v3_queue\.sh|algorithms\.maniflow\.cami\.train' >/dev/null; }
f2a_finished() { tail -n 1 "$F2A/runs/cami_v3_queue.out" 2>/dev/null | grep -q 'queue finished'; }
wait_turn() {
    if (( WAIT )); then
        log "waiting for $F2A/scripts/train_cami_v3_queue.sh to finish"
        local warned=0
        while f2a_active || ! f2a_finished; do
            if ! f2a_active && (( ! warned )); then
                log "the Force2Act queue is not running and has not logged 'queue finished': waiting for its restart (WAIT=0 to go on)"
                warned=1
            fi
            sleep 120
        done
        log "Force2Act: $(tail -n 1 "$F2A/runs/cami_v3_queue.out")"
    fi
    local idle=0
    until (( idle >= 2 )); do
        if (( $(gpu_apps) == 0 )); then idle=$((idle + 1)); else idle=0; fi
        sleep 60
    done
    log "GPU idle"
}

start() {   # start <container> <task> <variant> <tag> <overrides...>
    local name=$1 task=$2 variant=$3 tag=$4; shift 4
    local cami="+cami=$variant"; [[ $variant == baseline ]] && cami=""
    docker rm -f "$name" >/dev/null 2>&1
    docker run -d --name "$name" --gpus all --shm-size=8g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -e WANDB_MODE=offline -e TASK="$task" -e OMP_NUM_THREADS=1 --entrypoint "" -v "$REPO":/root/maniflow \
        -v "$HOME/.r3m":/root/.r3m -v "$DATA/${DIR[$task]}":/data maniflow-policy:latest \
        bash -c "cd /root/maniflow && bash scripts/train_tiago.sh image /data/${ZARR[$task]} $tag 0 0 $(echo $COMMON) $cami $*" >/dev/null
}

train() {   # train <task:variant>
    local task=${1%%:*} variant=${1##*:} rc attempt
    local name=mf_cami_${task}_${variant} tag=cami_$variant
    [[ $variant == baseline ]] && tag=baseline_retrain
    [[ -e $STATE/$name.done ]] && { log "$name: already finished, skipped"; return 0; }
    for (( attempt = 1; attempt <= RETRIES + 1; attempt++ )); do
        if [[ $(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null) == true ]]; then
            log "$name: already running, waiting for it"
        else
            log "$name: start (attempt $attempt)"
            start "$name" "$task" "$variant" "$tag" || { log "$name: docker run failed"; sleep 60; continue; }
        fi
        rc=$(docker wait "$name")
        if [[ $rc == 0 ]]; then touch "$STATE/$name.done"; log "$name: finished"; return 0; fi
        log "$name: exit code $rc, last line: $(docker logs --tail 1 "$name" 2>&1 | tail -c 200)"
        sleep 60
    done
    log "$name: FAILED after $((RETRIES + 1)) attempts"
    return 1
}

check_pair() {   # a few real batches of each run of the pair, side by side
    local r names=() task variant name rc peak=0 used diag
    for r in $1; do
        task=${r%%:*} variant=${r##*:} name=mf_camicheck_${task}_${variant}
        diag=cami.cond_diag_every=10; [[ $variant == baseline ]] && diag=""
        start "$name" "$task" "$variant" "camicheck_$variant" training.num_epochs=1 training.max_train_steps=$CHECK_STEPS \
            training.max_val_steps=2 training.resume=False checkpoint.save_ckpt=False $diag
        names+=("$name")
    done
    while [[ -n $(docker ps -q --filter name=mf_camicheck_) ]]; do
        used=$(gpu_used); (( used > peak )) && peak=$used; sleep 2
    done
    for name in "${names[@]}"; do
        rc=$(docker wait "$name")
        docker logs "$name" > "$STATE/$name.log" 2>&1
        docker rm "$name" >/dev/null
        if [[ $rc == 0 ]]; then log "check $name: ok"
        else log "check $name: FAILED (exit code $rc), see $STATE/$name.log"; check_failed=$((check_failed + 1)); fi
    done
    log "check [$1]: GPU peak ${peak} MiB for the whole card"
}

wait_turn
if (( CHECK )); then
    check_failed=0
    for pair in "${PAIRS[@]}"; do check_pair "$pair"; done
    log "check done, $check_failed failed"
    (( check_failed < 10 )) || { log "every check failed: nothing is trained"; exit 1; }
fi
failed=0
for pair in "${PAIRS[@]}"; do
    log "=== $pair"
    pids=()
    for r in $pair; do train "$r" & pids+=($!); sleep 30; done
    for p in "${pids[@]}"; do wait "$p" || failed=$((failed + 1)); done
done
log "queue finished, $failed run(s) failed"
