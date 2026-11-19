#include "../include/partition.hpp"

namespace partitions {

    // Some memory simulation parameters to determine how much memory is 
    // assigned where

    // We use a namespace for this to avoid passing args to many 
    // nested functions and to keep it clean

    // Memory reserved for amrex ops
    // in units of bytes!
    long long amrex_master = 0;  
    long long amrex_worker = 0;
    
    // Memory reserved for particles
    GPU_DEVICE GPU_MANAGED size_t max_particles = 0;

    // Called once and by every rank
    GPU_HOST void set_amrex_partition() {

        amrex_worker = 8LL * GB;
        amrex_master = 8LL * GB;

    }

    // Called once and by every rank
    GPU_HOST long long get_amrex_mem(bool is_master) {

        set_amrex_partition();

        return is_master ? amrex_master : amrex_worker;

    }

    // Calculates how many particles there is space for
    // Use this or set max particle count manually
    GPU_HOST void calculate_max_particles(int nranks, bool is_master, bool safe) {

        // Get available memory per rank
        size_t dummy = 0, rank_mem = 0;
        GPU_GET_MEM_INFO(&dummy, &rank_mem);

        // Subtract reserved by amrex
        long long reserved_mem = get_amrex_mem(is_master);
        rank_mem -= reserved_mem;

        MPI_Datatype MPI_SIZE_T = mpiSize_t();
        // Reduce to get total across devices                                                 
        size_t total_mem = 0;
        MPI_Allreduce(&rank_mem, &total_mem, 1, MPI_SIZE_T, MPI_SUM, MPI_COMM_WORLD);


        // Subtract small amount for safety
        if (safe) total_mem -= 1LL * GB;        
        
        // Subtract some for negative ions
        total_mem -= 5LL * GB;

        // Number of electron-ion pairs
        // ASSUME: one electron-ion pair is 142 bytes
        size_t bytes_per_pair = 142;

        max_particles = total_mem / bytes_per_pair;
        printf("For this machine across %d ranks, I calculate max particles %zu. \n", 
            nranks, max_particles);

        // Used for the resampling
        // Strict upper limit on particle count
        max_particles = InitConditions::max_electrons;

    }
}
