#pragma once 
#include "../backend.hpp"

namespace ShuffleFields {

    template <class T>
    GPU_KERNEL void reorder_field(T* old_field, T* new_field, const size_t* permutation, size_t len) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < len) {
            new_field[idx] = old_field[permutation[idx]];
        }
    }

    template <typename T>
    GPU_HOST void reorderFieldWithScratch(T* field, T* scratch, const size_t* permutation, size_t len) {
        
        auto cfg = make_launch_1d(len);
        GPU_LAUNCH_KERNEL(reorder_field<T>, cfg.grid, cfg.block, cfg.shmem, 0, 
            field, scratch, permutation, len);
        GPU_DEVICE_SYNCHRONIZE();

        // Copy reordered data back to original field
        GPU_MEMCPY_D2D_ASYNC(field, scratch, len * sizeof(T));
        
    }

    GPU_HOST void chunkFields(ElectronDataPtrs& data, size_t* permutation, size_t len) {
        
        // Allocate a single reusable scratch buffer
        void* scratch = static_cast<void*>(GPU_MALLOC(len * sizeof(double)));

        reorderFieldWithScratch(data.x, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.y, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.z, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.vx, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.vy, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.vz, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.Ex, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.Ey, static_cast<double*>(scratch), permutation, len);
        reorderFieldWithScratch(data.Ez, static_cast<double*>(scratch), permutation, len);

        // Reuse scratch for uint64_t
        GPU_FREE(scratch);
        scratch = static_cast<uint64_t*>(GPU_MALLOC(len * sizeof(uint64_t)));
        reorderFieldWithScratch(data.weight, static_cast<uint64_t*>(scratch), permutation, len);

        // Reuse scratch for bool
        GPU_FREE(scratch);
        scratch = static_cast<bool*>(GPU_MALLOC(len * sizeof(bool)));
        reorderFieldWithScratch(data.alive, static_cast<bool*>(scratch), permutation, len);

        GPU_FREE(scratch);
    }

    // For SEGMENTS of the field
    // After it has been broken into cells!!
    template<class T>
    GPU_KERNEL void reorder_field_int(T* old_field, T* new_field, int* permutation, size_t n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            new_field[idx] = old_field[permutation[idx]];
        }
    }

    template <typename T>
    GPU_HOST void reorderFieldSegment(T* field, int* permutation, size_t start, size_t count) {
        
        T* temp = static_cast<T*>(GPU_MALLOC(count * sizeof(T)));

        // Launch kernel to reorder the segment
        auto cfg = make_launch_1d(count);
        GPU_LAUNCH_KERNEL(reorder_field_int, cfg.grid, cfg.block, cfg.shmem, 0, 
            field + start, temp, permutation, count);

        // Copy reordered data back into original field
        GPU_MEMCPY_D2D_ASYNC(field + start, temp, count * sizeof(T));
        GPU_DEVICE_SYNCHRONIZE();
        GPU_FREE(temp);

    }

    GPU_HOST void permuteFields(ElectronDataPtrs& data, int* permutation, size_t start, size_t count) {
        reorderFieldSegment(data.x, permutation, start, count);
        reorderFieldSegment(data.y, permutation, start, count);
        reorderFieldSegment(data.z, permutation, start, count);
        reorderFieldSegment(data.vx, permutation, start, count);
        reorderFieldSegment(data.vy, permutation, start, count);
        reorderFieldSegment(data.vz, permutation, start, count);
        reorderFieldSegment(data.Ex, permutation, start, count);
        reorderFieldSegment(data.Ey, permutation, start, count);
        reorderFieldSegment(data.Ez, permutation, start, count);
        reorderFieldSegment(data.weight, permutation, start, count);
        reorderFieldSegment(data.alive, permutation, start, count);

        // Skip remaining_time and state, not needed
    }

}