#!/usr/bin/env bash
# Partition the 80 independent fits across exactly four user-selected devices.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 4 ]]; then
    echo "Usage: bash scripts/train_baselines.sh GPU0 GPU1 GPU2 GPU3" >&2
    exit 2
fi
if [[ $(printf '%s\n' "$@" | sort -u | wc -l) != 4 ]]; then
    echo "Select four distinct GPU IDs" >&2
    exit 2
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
other=(Xrf55 NTUHAR NTUHumanID WiCount WiFallact WiFallid WiGestureact WiGestureid RFNet)
train() {
    CUDA_VISIBLE_DEVICES="$1" python -u train_baselines.py train --device cuda \
        --root "${DATA_ROOT:-wifi_data}" --output "${OUTPUT:-checkpoints/baselines}" "${@:2}"
}
pids=()
train "$1" --tasks Widar3 --methods ResNet101 &
pids+=("$!")
(
    train "$2" --tasks Widar3 --methods ResNet50
    train "$2" --tasks "${other[@]}" --methods RNN GRU LSTM BiLSTM Transformer MLP
) &
pids+=("$!")
(
    train "$3" --tasks Widar3 --methods BiLSTM GRU
    train "$3" --tasks "${other[@]}" --methods ResNet101
) &
pids+=("$!")
(
    train "$4" --tasks Widar3 --methods LSTM RNN Transformer MLP
    train "$4" --tasks "${other[@]}" --methods ResNet50
) &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
