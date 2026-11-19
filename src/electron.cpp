#include "../include/electron.hpp"

GPU_DEVICE Electron::Electron(double x, double y, double z, double vx, double vy, double vz,
                              double Ex, double Ey, double Ez, double remaining_time, uint64_t weight, bool alive)
    : x(x), y(y), z(z), vx(vx), vy(vy), vz(vz), Ex(Ex), Ey(Ey), Ez(Ez), remaining_time(remaining_time), weight(weight), alive(alive) {}

GPU_DEVICE Electron::Electron()
    : x(0.0), y(0.0), z(0.0), vx(0.0), vy(0.0), vz(0.0), Ex(0.0), Ey(0.0), Ez(0.0), remaining_time(0.0), weight(0), alive(false) {}

GPU_HOST GPU_DEVICE ElectronDataPtrs::ElectronDataPtrs()
    : x(nullptr), y(nullptr), z(nullptr), vx(nullptr), vy(nullptr), vz(nullptr),
      Ex(nullptr), Ey(nullptr), Ez(nullptr), remaining_time(nullptr), weight(nullptr), alive(nullptr), state(nullptr) {}

GPU_DEVICE void ElectronDataPtrs::kill(size_t i) {

    x[i] = 0.0; y[i] = 0.0; z[i] = 0.0;
    vx[i] = 0.0; vy[i] = 0.0; vz[i] = 0.0;
    Ex[i] = 0.0; Ey[i] = 0.0; Ez[i] = 0.0;
    remaining_time[i] = 0.0;
    weight[i] = 0;
    alive[i] = false;

}

GPU_KERNEL void kill_kernel(ElectronDataPtrs& data, size_t i) {

    data.kill(i);
}

GPU_HOST void killFromHost(ElectronDataPtrs& data, size_t i) {

    auto cfg = make_launch_1d(1);
    GPU_LAUNCH_KERNEL(kill_kernel, cfg.grid, cfg.block, cfg.shmem, 0,
                      data, i);


}

GPU_KERNEL void kill_chunk_kernel(ElectronDataPtrs data, size_t num_to_kill,
                                  size_t start, size_t max) {

    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_to_kill) return;

    size_t idx = start + i;
    if (idx < max) {
        data.kill(idx);
    }
}

GPU_HOST void killChunk(ElectronDataPtrs& data, size_t num_to_kill, 
    size_t start_index, size_t max) {
    if (num_to_kill == 0) return; // avoid unneeded launch

    auto cfg = make_launch_1d(num_to_kill);
    GPU_LAUNCH_KERNEL(kill_chunk_kernel, cfg.grid, cfg.block, cfg.shmem, 0,
                      data, num_to_kill, start_index, max);
    GPU_DEVICE_SYNCHRONIZE();
   
}


GPU_KERNEL void initializeElectrons(ElectronDataPtrs data, size_t* n, size_t max, 
    double poisson_time) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < *n) {

        // Creates a seed from the current clock cycle and hashes it
        unsigned long long seed = Random::hash(i) ^ (unsigned long long) clock64();
        // Initialises the particle's random state
        rng::init(&data.state[i], seed, 0, 0);

        // Positions are initialised by the Gaussian
        // Alive is initialised by the Gaussian
        // Weight is initialised by the Gaussian
        data.vx[i] = 0.0;
        data.vy[i] = 0.0;
        data.vz[i] = en2velocity(InitConditions::initial_energy);
        data.Ex[i] = InitConditions::background_field_x;
        data.Ey[i] = InitConditions::background_field_y;
        data.Ez[i] = InitConditions::background_field_z;
        data.remaining_time[i] = poisson_time;

       
    }

    // Initialise the "dead" particles as dead
    if (i >= *n && i < max) {

        // Zero everything
        data.x[i] = 0.0;
        data.y[i] = 0.0;
        data.z[i] = 0.0;
        data.vx[i] = 0.0;
        data.vy[i] = 0.0;
        data.vz[i] = 0.0;
        data.Ex[i] = 0.0;
        data.Ey[i] = 0.0;
        data.Ez[i] = 0.0;
        data.alive[i] = false;
        data.remaining_time[i] = 0;
        data.weight[i] = static_cast<uint64_t>(0);

        // Initialise states in ALL slots
        unsigned long long seed = Random::hash(i) ^ (unsigned long long) clock64();
        rng::init(&data.state[i], seed, 0, 0);
    }

    
}

// For initialising "dead" particles only
GPU_KERNEL void initDead(ElectronDataPtrs data, size_t max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < max) {

        // Creates a seed from the current clock cycle and hashes it
        unsigned long long seed = Random::hash(i) ^ (unsigned long long) clock64();
        // Initialises the particle's random state
        rng::init(&data.state[i], seed, 0, 0);

        data.x[i] = 0.;
        data.y[i] = 0.;
        data.z[i] = 0.;

        data.vx[i] = 0.;
        data.vy[i] = 0.;
        data.vz[i] = 0.;

        data.Ex[i] = 0.;
        data.Ey[i] = 0.;
        data.Ez[i] = 0.;

        data.alive[i] = false;
        data.remaining_time[i] = 0;
        data.weight[i] = static_cast<uint64_t>(0);
    }

}

GPU_KERNEL void back_ionisation(ElectronDataPtrs data, size_t offset, 
    int num_cells, uint64_t w, double poisson_time) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_cells) return;

    // now convert the 1D idx to 3D coords
    int nxny = InitConditions::sizex * InitConditions::sizey;
    int iz = i / nxny;
    int rem = i % nxny;
    int iy = rem / InitConditions::sizex;
    int ix = rem % InitConditions::sizex;

    // cell centre
    double x = (ix + 0.5f) * InitConditions::grid_delta; 
    double y = (iy + 0.5f) * InitConditions::grid_delta;
    double z = (iz + 0.5f) * InitConditions::grid_delta;

    data.x[offset + i] = x;
    data.y[offset + i] = y;
    data.z[offset + i] = z;

    data.vz[offset + i] = en2velocity(InitConditions::initial_energy);
    data.Ex[offset + i] = InitConditions::background_field_x;
    data.Ey[offset + i] = InitConditions::background_field_y;
    data.Ez[offset + i] = InitConditions::background_field_z;
    data.remaining_time[offset + i] = poisson_time;
    data.alive[offset + i] = true;
    data.weight[offset + i] = w;

}


GPU_HOST ElectronSystem::ElectronSystem() {

    n = static_cast<size_t*>(GPU_MALLOC_MANAGED(sizeof(size_t), "Allocating electron n."));
    max = static_cast<size_t*>(GPU_MALLOC_MANAGED(sizeof(size_t), "Allocating electron max."));

}

GPU_HOST int ElectronSystem::particlesPerCell(bool& valid) {

    // How many rounded particles per cell can we lose?
    float threshold = 0.1f; 

    // num particles per cell
    float n = InitConditions::back_density * 
        InitConditions::grid_cell_volume;

    int bit = static_cast<int>(n);
    float frac = n - bit;

    int ni;

    if (frac < threshold) {
        ni = bit;  // round down
    } else if (frac > 1.0f - threshold) {
        ni = bit + 1;  // round up
    } else {
        printf("BACKGROUND IONISATION: Value %f is too far from an integer.\n", n);
        return 0;
    }

    if (ni < 1) {
        printf("BACKGROUND IONISATION: %f particles per cell rounds to zero; "
               "increase back_density or grid_delta.\n", n);
        return 0;
    }

    printf("BACKGROUND IONISATION: %f particles per cell -> weight %d per cell.\n", n, ni);

    valid = true;
    return ni;  // the ROUNDED value, not the truncated n

}

GPU_HOST void ElectronSystem::backIonisation(size_t* count, double poisson_time) {

    if (InitConditions::back_density == 0) return;

    printf("Proceeding with background ionsation...\n");

    bool valid = false;

    int num_cells = InitConditions::sizex * InitConditions::sizey *
        InitConditions::sizez;

    int n = particlesPerCell(valid);

    if (!valid) { printf("WARNING: No background ionisation is being used. \n"); return; }

    // One particle per cell is added, so make sure they all fit
    if (*count + static_cast<size_t>(num_cells) > *max) {
        printf("ERROR: Background ionisation needs %d slots on top of %zu existing electrons, "
               "but capacity is %zu.\n", num_cells, *count, *max);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    auto cfg = make_launch_1d(num_cells);
    GPU_LAUNCH_KERNEL(back_ionisation, cfg.grid, cfg.block, cfg.shmem, 0,
        data, *count, num_cells, static_cast<uint64_t>(n), poisson_time);

    // Add the added particles: one per cell (n is the per-particle weight, not a count)
    *count += static_cast<size_t>(num_cells);
    GPU_DEVICE_SYNCHRONIZE();


    
}

GPU_HOST void ElectronSystem::allocate() {

    size_t estimated_bytes = *max * 113;    // total electron byte requirement

    size_t free_mem, total_mem;
    GPU_GET_MEM_INFO(&free_mem, &total_mem);

    // Does a rough check to see we have enough memory
    if (estimated_bytes > free_mem) {
        std::cerr << "Error: Not enough GPU memory. Required: " << estimated_bytes
                << ", Available: " << free_mem << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    data.x = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron x."));
    data.y = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron y."));
    data.z = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron z."));

    data.vx = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron vx."));
    data.vy = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron vy."));
    data.vz = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron vz."));

    data.Ex = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron Ex."));
    data.Ey = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron Ey."));
    data.Ez = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron Ez."));

    data.remaining_time = static_cast<double*>(GPU_MALLOC(*max * sizeof(double), "Allocating electron clock."));
    data.weight = static_cast<uint64_t*>(GPU_MALLOC(*max * sizeof(uint64_t), "Allocating electron weight."));
    data.state = static_cast<rng_state_t*>(GPU_MALLOC(*max * sizeof(rng_state_t), "Allocating electron state."));
    data.alive = static_cast<bool*>(GPU_MALLOC(*max * sizeof(bool), "Allocating electron alive."));

    printf("Allocated electron memory for %zu particles!\n", *max);
}

GPU_HOST void ElectronSystem::initialize(double poisson_time) {

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   MPI_Comm_size(MPI_COMM_WORLD, &size);

    // how many ranks we initialise particles on
    int nranks = 4;

    *max = InitConditions::max_electrons;
    allocate(); 

    if (rank < nranks) {

        int final_n = makeBall(data);
        *n = static_cast<size_t>(final_n);

        // Initialise Gaussian info
        auto cfg = make_launch_1d(*n);
        GPU_LAUNCH_KERNEL(assignGaussianWeights, cfg.grid, cfg.block, cfg.shmem, 0, 
            data, n, nranks);

        // Initialise everything else
        cfg = make_launch_1d(*max);
        GPU_LAUNCH_KERNEL(initializeElectrons, cfg.grid, cfg.block, cfg.shmem, 0, 
            data, n, *max, poisson_time);

    } else {

        // This rank starts out with no particles
        *n = 0;

        auto cfg = make_launch_1d(*max);
        GPU_LAUNCH_KERNEL(initDead, cfg.grid, cfg.block, cfg.shmem, 0, 
            data, *max);
 
    }

    if constexpr (InitConditions::background_ionisation_enabled) {
        if (rank == 0) {
            backIonisation(n, poisson_time);
        }
    } else {
        if (rank == 0) printf("Background ionisation disabled in config; skipping.\n");
    }

    GPU_DEVICE_SYNCHRONIZE();

}

GPU_DEVICE void ElectronSystem::checkBounds(Electron& particle) {

    // Checks whether the electron has flown out of the domain
    bool out_of_bounds = false;

    if (particle.x >= (InitConditions::l_x) || particle.x <= 0) out_of_bounds = true;
    if (particle.y >= (InitConditions::l_y) || particle.y <= 0) out_of_bounds = true;
    if (particle.z >= (InitConditions::l_z) || particle.z <= 0) out_of_bounds = true;

    if (out_of_bounds) {
        particle.alive = false;
        particle.remaining_time = 0.0;
        particle.weight = 0;

    }
}

GPU_DEVICE Electron ElectronSystem::get(int index) {

        // Creates a new particle using information at the given index
        Electron particle;
        particle.x = this->data.x[index];
        particle.y = this->data.y[index];
        particle.z = this->data.z[index];
        particle.vx = this->data.vx[index];
        particle.vy = this->data.vy[index];
        particle.vz = this->data.vz[index];
        particle.Ex = this->data.Ex[index];
        particle.Ey = this->data.Ey[index];
        particle.Ez = this->data.Ez[index];
        particle.remaining_time = this->data.remaining_time[index];
        particle.weight = this->data.weight[index];
        particle.alive = this->data.alive[index];
        particle.state = this->data.state[index];

        return particle;
    }

GPU_DEVICE void ElectronSystem::save(Electron current_electron, int index) {

    // Returns particle to the array; "saves" it
    this->data.x[index] = current_electron.x;
    this->data.y[index] = current_electron.y;
    this->data.z[index] = current_electron.z;
    this->data.vx[index] = current_electron.vx;
    this->data.vy[index] = current_electron.vy;
    this->data.vz[index] = current_electron.vz;
    this->data.Ex[index] = current_electron.Ex;
    this->data.Ey[index] = current_electron.Ey;
    this->data.Ez[index] = current_electron.Ez;
    this->data.remaining_time[index] = current_electron.remaining_time;
    this->data.weight[index] = current_electron.weight;
    this->data.alive[index] = current_electron.alive;
    this->data.state[index] = current_electron.state;
}

GPU_HOST void ElectronSystem::free() {

    GPU_FREE(data.x);   GPU_FREE(data.y);   GPU_FREE(data.z);
    GPU_FREE(data.vx);   GPU_FREE(data.vy);   GPU_FREE(data.vz);
    GPU_FREE(data.Ex);   GPU_FREE(data.Ey);   GPU_FREE(data.Ez);
    GPU_FREE(data.remaining_time);   GPU_FREE(data.weight);
    GPU_FREE(data.alive);   GPU_FREE(data.state);

}

GPU_DEVICE void ElectronSystem::addElectron(Electron new_electron, size_t index) {

    if (index >= *max) printf("ERROR: Adding more ions than capacity!\n");

    this->data.x[index] = new_electron.x;
    this->data.y[index] = new_electron.y;
    this->data.z[index] = new_electron.z;
    this->data.vx[index] = new_electron.vx;
    this->data.vy[index] = new_electron.vy;
    this->data.vz[index] = new_electron.vz;
    this->data.Ex[index] = new_electron.Ex;
    this->data.Ey[index] = new_electron.Ey;
    this->data.Ez[index] = new_electron.Ez;
    this->data.weight[index] = new_electron.weight;

}




