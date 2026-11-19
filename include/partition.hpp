#pragma once 
#include <iostream>
#include <mpi.h>
#include "backend.hpp"
#include "init_conditions.hpp"
#include "device_helpers.hpp"

using namespace gpu;
namespace partitions {

    // Some memory simulation parameters to determine how much memory is 
    // assigned where

    // We use a namespace for this to avoid passing args to many 
    // nested functions and to keep it clean

    constexpr size_t GB = 1024LL * 1024LL * 1024LL;

    // Memory reserved for amrex ops
    // in units of bytes!
    extern long long amrex_master;  
    extern long long amrex_worker;
    
    // Memory reserved for particles
    extern GPU_DEVICE GPU_MANAGED size_t max_particles;

    // Minimum particle count per rank to trigger resampling
    constexpr size_t min_particles = 20000;
    
    // Helper functions
    GPU_HOST void set_amrex_partition();
    GPU_HOST long long get_amrex_mem(bool is_master);
    GPU_HOST void calculate_max_particles(int nranks, bool is_master, bool safe);

}