#pragma once
#include <cmath>
#include <iostream>
#include <cassert>
#include "random.hpp"
#include "constants.hpp"
#include "basic.hpp"
#include "electron.hpp"
#include "gas_type.hpp"
#include "backend.hpp"

/*
This file declares a number of structs and functions used for handling collisions. 
Functions directly related to calculating a collision index are located in collision_index.h.
*/

namespace Scattering {

    // Scattering angles for use in elastic, excitation, and ionisation collisions
    struct Angles {
        double psi;
        double chi;
        double theta;
        double phi;
    };

    // For electron impact ionization and Compton scattering
    struct TwoParticleEmissionAngles {
        double psi_particle_1;
        double chi_particle_1;
        double psi_particle_2;
        double chi_particle_2;
        double theta;
        double phi;
    };

    GPU_DEVICE Angles Isotropic(double vx, double vy, double vz, rng_state_t& state);

    GPU_DEVICE Angles Anisotropic(double vx, double vy, double vz, double initial_energy, rng_state_t& state);

    GPU_DEVICE TwoParticleEmissionAngles Ionization(double energy_scattered, double energy_ejected, float threshold_energy, double incident_energy, 
        double vx, double vy, double vz, rng_state_t& state);

    GPU_DEVICE  Angles ConvertAbsorptionEjectionAngles(Angles& AbsorptionEjectionAngles);

    GPU_DEVICE Angles ConvertIonizedAngles(TwoParticleEmissionAngles& CompleteAngles, int which_particle);

    GPU_DEVICE void SetVelocityAfterCollision(Electron* particle, Angles& ScatteredAngles, double vel);

} // namespace CollisionHandling