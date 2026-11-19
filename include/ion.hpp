#pragma once

#include "backend.hpp"
#include "init_conditions.hpp"
#include "basic.hpp"
#include "gaussian_ball.hpp"
#include "device_helpers.hpp"
#include <iostream>
#include <cassert>

using namespace GaussianSetup;
using namespace gpu;

struct Ion {
    double x, y, z;

    double mass;
    uint64_t weight;
    int charge;
    bool alive;

    GPU_DEVICE Ion(double x, double y, double z, double mass, int charge, uint64_t weight, int alive);

    GPU_DEVICE Ion();

};

struct IonDataPtrs {

    double* x;
    double* y;
    double* z;
    double* mass;
    uint64_t* weight;
    bool* alive;
    int* charge;  

    GPU_HOST GPU_DEVICE IonDataPtrs();
    GPU_HOST GPU_DEVICE void kill(size_t i);

};

GPU_KERNEL void initializeIons(IonDataPtrs data, size_t n, size_t max, 
    double* x, double* y, double* z, uint64_t* weight, bool* alive);
GPU_KERNEL void wipe_ions_kernel(IonDataPtrs data, size_t n);
GPU_HOST void wipeIons(IonDataPtrs data, size_t* n);

struct IonSystem {
    size_t* n;
    size_t* max;
    IonDataPtrs data;

    GPU_HOST IonSystem();
    GPU_HOST IonSystem(size_t N);

    GPU_HOST void allocate();
    GPU_HOST void initialize(double* x, double* y, double* z, uint64_t* weight, bool* alive);
    GPU_HOST void free();

    GPU_DEVICE void addIon(Ion new_ion, size_t index);

};