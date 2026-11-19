#include "../include/particle_system.hpp"

// Constructor 
GPU_HOST ParticleSystem::ParticleSystem(CSContainer* electron_cs_data, int devID, 
    double poisson_time) {

    device = devID;

    electrons = ElectronSystem();
    electrons.initialize(poisson_time);

    ions = IonSystem(*electrons.n);
    ions.initialize(electrons.data.x, electrons.data.y, electrons.data.z, electrons.data.weight, electrons.data.alive);

    printf("Initialised %zu electrons and %zu ions on device %d!\n", *electrons.n, *ions.n, device);

    cs_e = electron_cs_data;
    info = CollisionInfo::allocate();
     
    // Get collision timestep, nu_max etc. from cross-sections
    info->inform(cs_e, device);

    


}

// Destructor calls free func for safety
GPU_HOST ParticleSystem::~ParticleSystem() {
    free();
    
}

// Delete memory safely
GPU_HOST void ParticleSystem::free() {
    electrons.free();
    ions.free();
    printf("ParticleSystem memory freed from device %d! \n", device);
}

// Process electrons through one t_p
GPU_HOST void ParticleSystem::update(CollisionCounters* counters, double poisson_time, Fabs& mfs) {

    processElectrons(this->electrons, this->ions, this->info, this->cs_e, counters, poisson_time, mfs);
    
}