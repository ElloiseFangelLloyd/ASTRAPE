#pragma once

#include <vector>
#include <iostream>
#include "reorder_fields.hpp"
#include "cell.hpp"
#include "../backend.hpp"

using namespace gpu;

namespace Sort {
    // Sorts a single cell's particles by energy using rocPRIM
    GPU_HOST void sortInCell(Cell& cell, float* energy, ElectronDataPtrs& data) {
        
        size_t start = cell.start;
        size_t count = cell.stop - cell.start;
        if (count == 0) return;

        // Allocate device memory for keys and indices
        float* d_keys_in = static_cast<float*>(GPU_MALLOC(count * sizeof(float)));
        float* d_keys_out = static_cast<float*>(GPU_MALLOC(count * sizeof(float)));
        int* d_idx_in = static_cast<int*>(GPU_MALLOC(count * sizeof(int)));
        int* d_idx_out = static_cast<int*>(GPU_MALLOC(count * sizeof(int)));

        // Copy energy[start:stop] to d_keys_in
        GPU_MEMCPY_D2D_ASYNC(d_keys_in, energy + start, count * sizeof(float));

        // Initialize indices [0, 1, ..., count-1]
        std::vector<int> h_idx(count);
        for (size_t i = 0; i < count; i++) h_idx[i] = i;
        GPU_MEMCPY_H2D_ASYNC(d_idx_in, h_idx.data(), count * sizeof(int));

        GPU_DEVICE_SYNCHRONIZE();

        // Compute temp storage size
        void* d_temp_storage = nullptr;
        size_t temp_storage_bytes = 0;
        sorting::radixSort(
            d_temp_storage, temp_storage_bytes,
            d_keys_in, d_keys_out,
            d_idx_in, d_idx_out,
            count
        );

        d_temp_storage = GPU_MALLOC(temp_storage_bytes);

        // Perform the sort
        sorting::radixSort(
            d_temp_storage, temp_storage_bytes,
            d_keys_in, d_keys_out,
            d_idx_in, d_idx_out,
            count
        );

        // Apply permutation to fields
        ShuffleFields::permuteFields(data, d_idx_out, start, count);

        // Cleanup
        GPU_FREE(d_keys_in);
        GPU_FREE(d_keys_out);
        GPU_FREE(d_idx_in);
        GPU_FREE(d_idx_out);
        GPU_FREE(d_temp_storage);
    }

    // Main loop over cells
    GPU_HOST void sortCellsByEnergy(Cell* cells, int ncell, float* energy, ElectronDataPtrs& data) {
        
        for (int i = 0; i < ncell; i++) {
            sortInCell(cells[i], energy, data);
        }

        // We have sorted by the energy array, don't need it anymore
        GPU_FREE(energy);
        
    }

}

