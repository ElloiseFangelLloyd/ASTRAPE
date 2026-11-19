#include "../include/ion.hpp"

GPU_DEVICE Ion::Ion(double x, double y, double z, double mass, int charge, uint64_t weight, int alive) {}

GPU_DEVICE Ion::Ion()
        : x(0.0), y(0.0), z(0.0), mass(0), charge(0), weight(0), alive(false) {}

GPU_HOST GPU_DEVICE IonDataPtrs::IonDataPtrs()
        : x(nullptr), y(nullptr), z(nullptr), mass(nullptr), weight(nullptr), alive(nullptr), charge(nullptr) {}

GPU_HOST GPU_DEVICE void IonDataPtrs::kill(size_t i) {
    x[i] = 0.0; y[i] = 0.0; z[i] = 0.0;
    charge[i] = 0;
    weight[i] = 0;
    mass[i] = 0;
    alive[i] = false;
}

// Ions get same data as electrons for a quasineutral starting point
GPU_KERNEL void initializeIons(IonDataPtrs data, size_t n, size_t max, 
    double* x, double* y, double* z, uint64_t* weight, bool* alive) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {

        data.x[i] = x[i]; 
        data.y[i] = y[i]; 
        data.z[i] = z[i]; 
        data.mass[i] = InitConditions::default_mass;
        data.weight[i] = weight[i];
        data.alive[i] = alive[i];
        data.charge[i] = InitConditions::default_charge;
    }

    if (i >= n && i < max) {
        data.alive[i] = false;
        data.charge[i] = 0;
        data.weight[i] = 0;
    }
}

// In case we want to remove ions between deposition (kernel)
GPU_KERNEL void wipe_ions_kernel(IonDataPtrs data, size_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {

        data.kill(i);

    }

}

// In case we want to remove ions between deposition
void wipeIons(IonDataPtrs data, size_t* n) {

    auto cfg = make_launch_1d(*n);
    GPU_LAUNCH_KERNEL(wipe_ions_kernel, cfg.grid, cfg.block, cfg.shmem, 0, data, *n);

    printf("Wiped %zu ions! \n", *n);

    GPU_MEMSET(n, 0, sizeof(size_t));
    GPU_DEVICE_SYNCHRONIZE();


}

GPU_HOST IonSystem::IonSystem() {}

GPU_HOST IonSystem::IonSystem(size_t N) {

    n = static_cast<size_t*>(GPU_MALLOC_MANAGED(sizeof(size_t), "Allocating ion n."));
    max = static_cast<size_t*>(GPU_MALLOC_MANAGED(sizeof(size_t), "Allocating ion max."));

    *n = N;
    *max = InitConditions::max_ions;
    
    // Prefetch managed memory to the GPU
    GPU_MEM_PREFETCH_ASYNC(n, sizeof(size_t), GPUDevice::GPU);
    GPU_MEM_PREFETCH_ASYNC(max, sizeof(size_t), GPUDevice::GPU);

}


GPU_HOST void IonSystem::allocate() {

    data.x = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating ion x."));
    data.y = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating ion y."));
    data.z = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating ion z."));

    data.mass = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating ion mass."));
    data.weight = static_cast<uint64_t*>(GPU_MALLOC(*max * sizeof(uint64_t), "Allocating ion weight."));
    data.charge = static_cast<int*>(GPU_MALLOC(*max * sizeof(int), "Allocating ion charge."));
    data.alive = static_cast<bool*>(GPU_MALLOC(*max * sizeof(bool), "Allocating ion alive."));

}

GPU_HOST void IonSystem::initialize(double* x, double* y, double* z, 
    uint64_t* weight, bool* alive) {

    // Allocate memory on the device
    allocate();

    // Launch kernel to initialise ion data
    auto cfg = make_launch_1d(*max);
    GPU_LAUNCH_KERNEL(initializeIons, cfg.grid, cfg.block, cfg.shmem, 0, data, *n, *max, x, y, z, weight, alive);

}

// Safe destructor
GPU_HOST void IonSystem::free() {

    GPU_FREE(data.x);
    GPU_FREE(data.y);
    GPU_FREE(data.z);

    GPU_FREE(data.mass);
    GPU_FREE(data.weight);
    GPU_FREE(data.charge);
    GPU_FREE(data.alive);

}

// Appends an ion into the array
// Assumes its data is already set
GPU_DEVICE void IonSystem::addIon(Ion new_ion, size_t index) {

    if (index >= *max) printf("ERROR: Adding more ions than capacity!\n");
    
    this->data.x[index] = new_ion.x;
    this->data.y[index] = new_ion.y;
    this->data.z[index] = new_ion.z;
    this->data.mass[index] = new_ion.mass;
    this->data.weight[index] = new_ion.weight;
    this->data.alive[index] = new_ion.alive;
    this->data.charge[index] = new_ion.charge;
    
}


