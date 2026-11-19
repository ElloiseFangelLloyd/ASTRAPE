#pragma once

#include "backend.hpp"
#include <mpi.h>

using namespace gpu;

GPU_HOST inline int getNumRanks() {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
}

GPU_HOST inline MPI_Datatype mpiSize_t() {
    MPI_Datatype t = MPI_DATATYPE_NULL;
    MPI_Type_match_size(MPI_TYPECLASS_INTEGER, sizeof(size_t), &t);
    return t;
}


// Read a size_t stored in device mem safely for host logic
GPU_HOST inline size_t readDeviceSize_t(const size_t* d_ptr) {
    size_t h{};
    GPU_MEMCPY_D2H_ASYNC(&h, d_ptr, sizeof(size_t));
    GPU_DEVICE_SYNCHRONIZE();
    return h;
}


GPU_HOST inline size_t globalCount(size_t* local_n) {
    
    size_t global_n = 0;
    MPI_Datatype MPI_SIZE_T = mpiSize_t();
    MPI_Allreduce(local_n, &global_n, 1, MPI_SIZE_T, MPI_SUM, MPI_COMM_WORLD);
    
    return global_n;
}


// for counters and the like
template<class T>
GPU_HOST inline T* makeDeviceVar() {
    
    T* ctr = static_cast<T*>(GPU_MALLOC(sizeof(T)));
    GPU_MEMSET(ctr, 0, sizeof(T));
    return ctr;

}

// for counters and the like
template<class T>
GPU_HOST inline T* makeManagedVar() {
    
    T* ctr = static_cast<T*>(GPU_MALLOC_MANAGED(sizeof(T)));
    GPU_MEMSET(ctr, 0, sizeof(T));
    return ctr;

}

// fetch a variable from the device 
// Option for freeing the variable afterwards
template<class T>
GPU_HOST inline T getDeviceVar(T* device_var, bool free = false) {
    
    T host_var = 0; 
    GPU_MEMCPY_D2H_ASYNC(&host_var, device_var, sizeof(T));
    GPU_DEVICE_SYNCHRONIZE();
    
    if (free) GPU_FREE(device_var);

    return host_var;

}



