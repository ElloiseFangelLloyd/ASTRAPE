#pragma once
#include "random.hpp"
#include "constants.hpp"
#include "basic.hpp"
#include "cs_container.hpp"
#include "cs_data.hpp"
#include "init_conditions.hpp"
#include "backend.hpp"

namespace NullCollision { 

    GPU_HOST GPU_DEVICE int search(double arr[], int size, double target);

    GPU_DEVICE bool doesCollisionOccur(Random::rng_state_t &state);

    GPU_DEVICE bool isNullCollision(double sum_CS, double v_mag, double nu_max, Random::rng_state_t &state);

    GPU_DEVICE int calculateCollisionProcess(double sum_CS, Random::rng_state_t &state,
        CSContainer *cs, double energy_in);

    GPU_DEVICE double calculateSumCS(double energy, CSContainer* cs);

    GPU_DEVICE int getCollisionProcess(double vx, double vy, double vz, double nu_max, Random::rng_state_t &state, 
        CSContainer *cs);

    GPU_DEVICE int getCollisionIndex(int collision_process, CSContainer *cs);

    GPU_DEVICE double getMaxCollisionFreq(CSContainer *cs);

    GPU_KERNEL void compute_nu_max(CSContainer* cs, double* out);

    GPU_KERNEL void read_container_size(const CSContainer* cs, int* out);

    GPU_DEVICE float getThresholdEnergy(double collision_process, CSContainer* cs);

    GPU_DEVICE double getMolWeight(double collision_process, CSContainer* cs);

    GPU_DEVICE double getShapeParam(double collisionProcess, CSContainer* cs);

} // namespace NullCollision
