#pragma once
#include "cs_data.hpp"
#include "backend.hpp"

// A container for all cross-section data
// One instance on each rank
// A basic vector-like structure to store cs tables

// No allocator here: must allocate manually

class CSContainer {
public:
    GPU_HOST GPU_DEVICE CSContainer(void);
    CSContainer(const CSContainer&) = delete;
    CSContainer& operator=(CSContainer&) = delete;
    GPU_HOST GPU_DEVICE CSContainer(CSContainer &&other) noexcept;
    GPU_HOST CSContainer& operator=(CSContainer&& other) noexcept;
    GPU_HOST ~CSContainer(void);

    GPU_DEVICE unsigned int size(void) const { return vsize_; }
    GPU_DEVICE CSData& get_cs(int i);
    GPU_DEVICE double* get_energy(int i);
    GPU_DEVICE CSData& operator[](unsigned int i);
    GPU_HOST void try_free();

    CSData *element_;
    unsigned int vsize_;
    unsigned int capacity_;
};