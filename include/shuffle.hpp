#pragma once

#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/partition.h>
#include <thrust/execution_policy.h>
#include <cassert>
#include <omp.h>
#include "backend.hpp"
#include "electron.hpp"


namespace Shuffle {

    namespace Serial {
        
        // A SERIAL function to partition the arrays
        // Zero memory overhead, but serial
        // Use if memory is extremely tight or for small arrays
        // May take over a minute if n > 10^6
        GPU_KERNEL void partition(ElectronDataPtrs data, size_t* n) {
            size_t left = 0;
            size_t right = *n - 1;

            while (left <= right) {
                // Move left forward until it finds a dead particle
                while (left <= right && data.alive[left]) left++;

                // Move right backward until it finds a live particle
                while (left <= right && !data.alive[right]) right--;

                if (left < right) {
                    // Swap all fields between left and right
                    double dtmp;
                    uint64_t utmp;
                    bool btmp;

                    // Position
                    dtmp = data.x[left]; data.x[left] = data.x[right]; data.x[right] = dtmp;
                    dtmp = data.y[left]; data.y[left] = data.y[right]; data.y[right] = dtmp;
                    dtmp = data.z[left]; data.z[left] = data.z[right]; data.z[right] = dtmp;

                    // Velocity
                    dtmp = data.vx[left]; data.vx[left] = data.vx[right]; data.vx[right] = dtmp;
                    dtmp = data.vy[left]; data.vy[left] = data.vy[right]; data.vy[right] = dtmp;
                    dtmp = data.vz[left]; data.vz[left] = data.vz[right]; data.vz[right] = dtmp;

                    // Electric field
                    dtmp = data.Ex[left]; data.Ex[left] = data.Ex[right]; data.Ex[right] = dtmp;
                    dtmp = data.Ey[left]; data.Ey[left] = data.Ey[right]; data.Ey[right] = dtmp;
                    dtmp = data.Ez[left]; data.Ez[left] = data.Ez[right]; data.Ez[right] = dtmp;

                    // Remaining time
                    dtmp = data.remaining_time[left]; data.remaining_time[left] = data.remaining_time[right]; data.remaining_time[right] = dtmp;

                    // Weight
                    utmp = data.weight[left]; data.weight[left] = data.weight[right]; data.weight[right] = utmp;

                    // Alive flag
                    btmp = data.alive[left]; data.alive[left] = data.alive[right]; data.alive[right] = btmp;

                    // Move pointers inward
                    left++;
                    right--;
                }
            }
        }

        // Shuffles dead particles to the end of the array
        // Calls the serial shuffle function
        // Do not use for *n > 10^5
        GPU_HOST void shuffleZombies(ElectronDataPtrs& data, size_t* n) {

            GPU_LAUNCH_KERNEL(partition, 1, 1, 0, 0, data, n);
            GPU_DEVICE_SYNCHRONIZE();

        }

    }

    namespace Parallel {

        // Create this so we can use the thrust device vector
        struct IsAlive {
            bool* alive;
            GPU_HOST GPU_DEVICE
            IsAlive(bool* a) : alive(a) {}

            GPU_HOST GPU_DEVICE
            bool operator()(const size_t& i) const {
                return alive[i];
            }
        };

        // Reorders one data field based on an index array
        template <typename T>
        GPU_KERNEL void reorder(T* field, const size_t* indices, T* output, size_t alive_count) {
            size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < alive_count) {
                output[i] = field[indices[i]];
            }
        }

        // Allocs, reorders and frees data arrays for transfer of temp data
        template <typename T>
        GPU_HOST void reorderField(T* field, thrust::device_vector<size_t>& indices, size_t alive_count) {
            
            T* temp = static_cast<T*>(GPU_MALLOC(alive_count * sizeof(T)));

            size_t* d_indices = thrust::raw_pointer_cast(indices.data());

            auto cfg = make_launch_1d(alive_count);
            GPU_LAUNCH_KERNEL(reorder, cfg.grid, cfg.block, cfg.shmem, 0, 
                field, d_indices, temp, alive_count);

            GPU_MEMCPY_D2D_ASYNC(field, temp, alive_count * sizeof(T));

            GPU_DEVICE_SYNCHRONIZE();

            GPU_FREE(temp);

        }

        // We only reorder the alive_count particles, and there may be some 
        // falsely marked alive at the end 
        // Kill those
        GPU_KERNEL void kill_dead_particles(ElectronDataPtrs& data, size_t start, size_t end) {
            size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i + start < end) {
                data.kill(i + start);
            }
        }


        using namespace std;
        GPU_HOST void shuffleZombies(ElectronDataPtrs& data, size_t n, size_t max) {
                    
            int rank, num_ranks;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
            
            // Create index array
            thrust::device_vector<size_t> indices(n);
            thrust::sequence(indices.begin(), indices.end());

            // Partition indices based on alive status
            auto new_end = thrust::stable_partition(
                thrust::device,
                indices.begin(), indices.end(),
                IsAlive(data.alive)
            );

            MPI_Barrier(MPI_COMM_WORLD);

            size_t alive_count = new_end - indices.begin();

            // Reorder each field using alive_count
            reorderField(data.x, indices, alive_count);
            reorderField(data.y, indices, alive_count);
            reorderField(data.z, indices, alive_count);

            reorderField(data.vx, indices, alive_count);
            reorderField(data.vy, indices, alive_count);
            reorderField(data.vz, indices, alive_count);

            reorderField(data.Ex, indices, alive_count);
            reorderField(data.Ey, indices, alive_count);
            reorderField(data.Ez, indices, alive_count);

            reorderField(data.remaining_time, indices, alive_count);
            reorderField(data.weight, indices, alive_count);
            reorderField(data.alive, indices, alive_count);

            // Because before, we only reorder alive_count
            if (alive_count < n) {
        
                size_t num_to_kill = n - alive_count;
                killChunk(data, num_to_kill, alive_count, max);
                GPU_DEVICE_SYNCHRONIZE();

            }

        }

    }


    GPU_HOST void moveZombies(ElectronDataPtrs& data, size_t* n, size_t max, bool parallel = true) {

        if (parallel) Parallel::shuffleZombies(data, *n, max);
        else Serial::shuffleZombies(data, n);

    }



}