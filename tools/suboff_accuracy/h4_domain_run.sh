#!/bin/bash
# SUBOFF H4 Domain Size Study
# Runs the SUBOFF solver with different domain sizes at Re=1e6

set -e
export LC_ALL=C

# Parameters
HULL_LENGTH=200.0
RE=1000000.0
OUTPUT_DIR=/tmp/sah4_domain

mkdir -p $OUTPUT_DIR

# Domain sizes: 4Lx3D, 4Lx5D, 4Lx8D, 8Lx3D, 8Lx5D, 8Lx8D, 12Lx5D
DOMAINS=("4L 3D" "4L 5D" "4L 8D" "8L 3D" "8L 5D" "8L 8D" "12L 5D")

for DOMAIN in "${DOMAINS[@]}"; do
    echo "Running domain: $DOMAIN"
    python3 /root/tp-agent/work/m35949/tools/suboff_accuracy/h4_domain_bc.py \
        --domain $DOMAIN \
        --re $RE \
        --hull-length $HULL_LENGTH \
        --output $OUTPUT_DIR/sah4_domain_${DOMAIN// /_}.json
done

echo "All domain runs completed."
