#pragma once
#include <iostream>
#include <fstream>
#include <string>
#include <cmath>
#include <mpi.h>
#include <cstddef>
#include <iomanip> 
#include <sstream>  // for std::ostringstream
#include <vector>
#include <random>
#include <unordered_set>
#include <algorithm>
#include <cstdint>
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include "backend.hpp"
#include "poisson/fabs.hpp"
#include "basic.hpp"
#include "constants.hpp"
#include "electron.hpp"
#include "counters.hpp"

using namespace std;
using namespace gpu;

namespace WriteOut {

    // For binary particle output
    struct ParticleOutput {
        double x, y, z;
        double vx, vy, vz;
        double Ex, Ey, Ez;
        uint64_t weight;
    };


    // For swarms
    struct ParticleData {
        double avg_energy;
        double avg_x;
        double avg_y;
        double avg_z;
        double avg_vx;
        double avg_vy;
        double avg_vz;
        double avg_x2;
        double avg_y2;
        double avg_z2;
        double avg_x_vx;
        double avg_y_vy;
        double avg_z_vz;
        CollisionCounters* counters;
    };

    // For swarms
    // use size_t rather than counters to match mpi types
    struct ParticleDataFlat {
        double energy;
        double x;
        double y;
        double z;
        double vx;
        double vy;
        double vz;
        double x2;
        double y2;
        double z2;
        double x_vx;
        double y_vy;
        double z_vz; 
        size_t generated;
        size_t attached;
        // Weighted (physical) quantities for transport data
        uint64_t weighted_n;
        size_t ionised_w;
        size_t photoionised_w;
        size_t attached_w;
    };

    template <typename T>
    GPU_KERNEL void reduceToBlock(T* input, size_t count, T* output) {
        
        extern __shared__ char smem[];
        T* sdata = reinterpret_cast<T*>(smem);

        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        // Initialize shared memory
    
        sdata[tid] = (i < count) ? input[i] : static_cast<T>(0);
    
        __syncthreads();

        // Reduction in shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }
        int j = gridDim.x;

        // Write result for this block to global memory
        if (tid == 0) {
            output[blockIdx.x] = sdata[0];
        }
    }

    template <typename T>
    GPU_KERNEL void reduceToGrid(T* input, size_t count, T* output) {

        // Bypasses types so is not safe but avoids compiler errors
        // ugly but works
        extern __shared__ char smem[];
        T* sdata = reinterpret_cast<T*>(smem);


        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        // Initialize shared memory
        sdata[tid] = static_cast<T>(0);
        __syncthreads();

        // In case of more elements 
        for (int k = threadIdx.x; k < count; k += blockDim.x){
            sdata[tid] += input[k];
        }
        __syncthreads();

        // Reduction in shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }
        int j = gridDim.x;

        // Write result for this block to global memory
        if (tid == 0) {
            output[blockIdx.x] = sdata[0];
        }
    }

    template <typename T>
    GPU_HOST void getAverage(ParticleDataFlat& Output, T n) {

        double total = static_cast<double>(n);

        Output.energy /= total;

        Output.x /= total;
        Output.y /= total;
        Output.z /= total;

        Output.vx /= total;
        Output.vy /= total;
        Output.vz /= total;

        Output.x2 /= total;
        Output.y2 /= total;
        Output.z2 /= total;

        Output.x_vx /= total;
        Output.y_vy /= total;
        Output.z_vz /= total;

    }

  GPU_KERNEL void atomicCount (uint64_t* data, size_t n, unsigned long long* sum);

    // For swarm data
    GPU_HOST ParticleDataFlat makeOutputData(ElectronDataPtrs data, size_t electron_count);
    GPU_KERNEL void calcSwarm(ElectronDataPtrs data, double* energy_arr, double* x2_arr, double* y2_arr, double* z2_arr, 
        double* x_vx_arr, double* y_vy_arr, double* z_vz_arr, size_t n);
    GPU_HOST void computeSums(ElectronDataPtrs data, size_t electron_count, double* energy, double* x, double* y, double* z, 
        double* vx, double* vy, double* vz, double* x2, double* y2, double* z2, double* xvx, double* yvy, double* zvz);
    GPU_HOST ParticleDataFlat runParticleReduction(ParticleDataFlat local_data);
    GPU_KERNEL void weight_kernel (ElectronDataPtrs data, size_t n);
    GPU_KERNEL void deweight_kernel (ElectronDataPtrs data, size_t n);
    GPU_HOST void assignWeights (ElectronDataPtrs data, size_t n);
    GPU_HOST void removeWeights (ElectronDataPtrs data, size_t n);
    GPU_HOST uint64_t calcTotalWeight (uint64_t* weight, size_t n);
    GPU_HOST void generateParticleOutput(ParticleDataFlat Output, std::ofstream &OutFile, double simulation_time, double poisson_timestep, int electron_count);
    GPU_HOST double swarmData(ElectronDataPtrs data, size_t local_n, size_t global_n, int master, ofstream& outfile, 
        double current_time, CollisionCounters* ctrs, double poisson_time);

    // Performance logging
    GPU_HOST void logPerformance(double t1, double t2, size_t local_N, int master);

    // For binary data (ALL PARTICLES)
    GPU_HOST void binaryParticleData(const ElectronSystem& electrons, double simulation_time);

    // Overload to just print out for some particles
    GPU_HOST void binaryParticleData(const ElectronSystem& electrons, double simulation_time, size_t num_particles_to_output);

    // Outputs the amrex fields
    GPU_HOST void binaryFieldData(const Fabs& mfs, double simulation_time, bool is_master);
    GPU_HOST void binaryDensityData(const Fabs& mfs, double simulation_time, bool is_master);
    GPU_HOST void binaryData(double t, ElectronSystem electrons, Fabs& mfs, bool is_master);
}
