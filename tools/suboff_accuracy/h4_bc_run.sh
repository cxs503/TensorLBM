#!/bin/bash
# SUBOFF H4 Boundary Condition Variants
# Runs the SUBOFF solver with different BC variants at Re=1e6

set -e
export LC_ALL=C

# Parameters
HULL_LENGTH=200.0
RE=1000000.0
OUTPUT_DIR=/tmp/sah4_bc

mkdir -p $OUTPUT_DIR

# BC variants: inlet_zg, outlet_extrap, side_slip
BC_VARIANTS=("inlet_zg" "outlet_extrap" "side_slip")

for BC in "${BC_VARIANTS[@]}"; do
    echo "Running BC variant: $BC"
    python3 /root/tp-agent/work/m35949/tools/suboff_accuracy/h4_domain_bc.py \
        --bc $BC \
        --re $RE \
        --hull-length $HULL_LENGTH \
        --output $OUTPUT_DIR/sah4_bc_${BC}.json
done

echo "All BC runs completed."
