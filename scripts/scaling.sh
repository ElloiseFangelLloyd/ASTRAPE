#!/bin/bash
#SBATCH --job-name=particles   # Job name
#SBATCH --output=output_%j.txt     # Output file
#SBATCH --error=error_%j.txt       # Error file
#SBATCH --partition=standard-g
#SBATCH -c 7
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --nodes=8
#SBATCH --time=01:00:00
#SBATCH --account=project_465001719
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

#srun -c 7 --nodes=1 --ntasks-per-node=1 ./gpu_affinity.sh ./particles


for ((i=1; i<=8; i++)); do
    echo "Running iteration on $i nodes."

    # Run 
    srun -c 7 --nodes=$i --ntasks-per-node=8 ./gpu-affinity.sh ./particles

    echo "Iteration $i completed."
done


