#pragma once
#include <cmath>
#include <cassert>
#include "random.hpp"
#include "constants.hpp"
#include "basic.hpp"
#include "scattering.hpp"
#include "electron.hpp"
#include "ion.hpp"
#include "gas_type.hpp"
#include "bench_config.hpp"
#include "counters.hpp"
#include "collision_helpers.hpp"
#include "backend.hpp"

/*
This file declares the functions for each possible type of collision.
These are defined as DEVICE functions because they should only ever be 
called from the device.
*/

namespace Collisions {

    GPU_DEVICE  void elastic(Electron* incident, double molecular_weight, Random::rng_state_t &state);

    GPU_DEVICE  void excitation(Electron* incident, float threshold_energy, Random::rng_state_t &state);

    GPU_DEVICE  void ionization(Electron* incident, Electron* secondary, Electron* photo, 
        Ion* ion, Ion* photoion, float threshold_energy,
        rng_state_t& state, CollisionCounters* counters, bool& ionized, double shape_param);

    GPU_DEVICE  void attachment(Electron* incident, Ion* ion, 
        float threshold_energy, CollisionCounters* counters, bool& attached);

    GPU_DEVICE void photoionization(Electron* incident, Electron* photo, Ion* photoion, 
        CollisionCounters* counters, bool& photoionized);

} // namespace Collisions
