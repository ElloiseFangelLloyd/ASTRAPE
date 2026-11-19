#pragma once

#include <omp.h>
#include <cassert>
#include <iostream>
#include "electron.hpp"
#include "ion.hpp"
#include "collision_info.hpp"
#include "cs_container.hpp"
#include "update.hpp"
#include "counters.hpp"
#include "poisson/fabs.hpp"
#include "backend.hpp"

class ParticleSystem {
public:

    ElectronSystem electrons; 
    IonSystem ions;
    CollisionInfo* info;    // small info struct with t_c, nu_max
    CSContainer* cs_e;    // electron cross-sections
    int device;     // device id

    // Constructor 
    GPU_HOST ParticleSystem(CSContainer* electron_cs_data, int devID, double poisson_time);

    // Destructor
    GPU_HOST ~ParticleSystem();

    GPU_HOST void free();
    GPU_HOST void update(CollisionCounters* counters, double poisson_time, Fabs& mfs);
    
    
};