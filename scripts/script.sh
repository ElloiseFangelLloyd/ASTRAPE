#!/bin/bash
#SBATCH --job-name=particles   # Job name
#SBATCH --output=output_%j.txt     # Output file
#SBATCH --error=error_%j.txt       # Error file
#SBATCH --partition=standard-g
#SBATCH -c 7
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --nodes=1
#SBATCH --time=00:10:00
#SBATCH --account=project_465002578
#SBATCH --hint=nomultithread

# Load necessary modules
module load LUMI
module load partition/G
module load rocm
module load buildtools

# Set environment variables
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_OFI_NIC_POLICY=NUMA

chmod +x gpu-affinity.sh



# Run 
srun -c 7 --ntasks-per-node=8 ./gpu-affinity.sh ./particles


source ./experiment_args.sh

echo "Running experiment: $EXPERIMENT_NAME"
echo "Runtime options:"
echo "  leader     = $RUNTIME_LEADER"
echo "  resample   = $RUNTIME_RESAMPLE"
echo "  chatty     = $RUNTIME_CHATTY"
echo "  output_interval = $RUNTIME_OUTPUT_INTERVAL"
echo "  atmosphere = $ATMOSPHERE_FILE"

echo "Atmosphere file:"
cat "$ATMOSPHERE_FILE"

srun -c 7 --ntasks-per-node=8 ./gpu-affinity.sh ./particles \
    --leader "$RUNTIME_LEADER" \
    --resample "$RUNTIME_RESAMPLE" \
    --chatty "$RUNTIME_CHATTY" \
    --output-interval "$RUNTIME_OUTPUT_INTERVAL" \
    --atmosphere "$ATMOSPHERE_FILE"


echo "Done."
