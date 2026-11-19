#pragma once

#include "backend.hpp"
#include <chrono>
#include "init_conditions.hpp"
#include "random.hpp"
#include "basic.hpp"
#include "gaussian_ball.hpp"
#include "device_helpers.hpp"
#include <iostream>
#include <cassert>

using namespace Random;
using namespace GaussianSetup;
using namespace gpu;

struct Electron {
    double x, y, z;
    double vx, vy, vz;
    double Ex, Ey, Ez;
    double remaining_time;
    uint64_t weight;
    bool alive;
    rng_state_t state;

    GPU_DEVICE Electron(double x, double y, double z, double vx, double vy, double vz,
                        double Ex, double Ey, double Ez, double remaining_time, uint64_t weight, bool alive);

    GPU_DEVICE Electron();
};

struct ElectronDataPtrs {
    double *x, *y, *z;
    double *vx, *vy, *vz;
    double *Ex, *Ey, *Ez;
    double *remaining_time;
    uint64_t *weight;
    bool *alive;
    rng_state_t *state;

    GPU_HOST GPU_DEVICE ElectronDataPtrs();

    GPU_DEVICE void kill(size_t i);
};

GPU_KERNEL void kill_kernel(ElectronDataPtrs& data, size_t i);
GPU_HOST void killFromHost(ElectronDataPtrs& data, size_t i);
GPU_HOST void killChunk(ElectronDataPtrs& data, size_t num_to_kill, 
    size_t start_index, size_t max);
GPU_KERNEL void kill_chunk_kernel(ElectronDataPtrs data, size_t num_to_kill, 
    size_t start, size_t max);
GPU_KERNEL void initializeElectrons(ElectronDataPtrs data, size_t* n, size_t max, 
    double poisson_time);
GPU_KERNEL void initDead(ElectronDataPtrs data, size_t max);
GPU_KERNEL void back_ionisation(ElectronDataPtrs data, size_t offset, 
    int num_cells, uint64_t w, double poisson_time);

struct ElectronSystem {
    size_t* n;
    size_t* max;
    ElectronDataPtrs data;

    GPU_HOST ElectronSystem();

    GPU_HOST void allocate();
    GPU_HOST void initialize(double poisson_time);
    GPU_HOST void free();

    GPU_HOST void backIonisation(size_t* count, double poisson_time);
    GPU_HOST int particlesPerCell(bool& valid);

    GPU_DEVICE void checkBounds(Electron& particle);
    GPU_DEVICE Electron get(int index);
    GPU_DEVICE void save(Electron current_electron, int index);
    GPU_DEVICE void addElectron(Electron new_electron, size_t index);

};