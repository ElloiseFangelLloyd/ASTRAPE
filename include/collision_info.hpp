#pragma once

#include <iostream>
#include <cassert>
#include "backend.hpp"
#include "constants.hpp"
#include "cs_container.hpp"
#include "null_collision.hpp"

struct CollisionInfo {
    double dt;
    double nu_max;
    int number_of_collisions;

    // Default constructor
    GPU_HOST GPU_DEVICE CollisionInfo()
        : dt(0.0), nu_max(0.0), number_of_collisions(0) {}

    // Parameterized constructor
    GPU_HOST GPU_DEVICE CollisionInfo(double dt, double nu_max, int number_of_collisions)
        : dt(dt), nu_max(nu_max), number_of_collisions(number_of_collisions) {}

    // Method to print collision info
    GPU_HOST GPU_DEVICE void chat(int device) const {
        printf("Device %d: I have a max collision frequency of %g (s-1) and a collision timestep of %g (s)! \n", device, nu_max, dt);
    }

    // Method to check collision info
    GPU_HOST GPU_DEVICE void check(int device) const {
        assert(dt > 0 && !isnan(dt) && "Collision timestep is negative or NaN!!");
        if (dt < 1e-13) printf("WARNING: Device %d has very small values of collision timestep. I may run slowly. dt: %g \n", device, dt);
    }

    // Method to allocate managed memory
    static CollisionInfo* allocate() {
        
        CollisionInfo* info = static_cast<CollisionInfo*>(GPU_MALLOC_MANAGED(sizeof(CollisionInfo)));

        return info;
    }


    // Method to initialize CollisionInfo
    GPU_HOST GPU_DEVICE void initialize(double dt, double nu_max, int number_of_collisions) {
        this->dt = dt;
        this->nu_max = nu_max;
        this->number_of_collisions = number_of_collisions;
    }

    // Calculate values for collision info
    void inform(CSContainer* d_cross_sections, int device) {
        
        // Get no. of collisions
        int* d_n = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_LAUNCH_KERNEL(NullCollision::read_container_size, 1, 1, 0, 0, 
            d_cross_sections, d_n);
        GPU_MEMCPY_D2H_ASYNC(&this->number_of_collisions, d_n, sizeof(int));
        GPU_DEVICE_SYNCHRONIZE();
        GPU_FREE(d_n);

        // Get nu_max
        double* d_out = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        GPU_LAUNCH_KERNEL(NullCollision::compute_nu_max, 1, 1, 0, 0, 
            d_cross_sections, d_out);
        GPU_MEMCPY_D2H_ASYNC(&this->nu_max, d_out, sizeof(double));
        GPU_DEVICE_SYNCHRONIZE();
        GPU_FREE(d_out);

        // Collision timestep
        this->dt = constants::delta / this->nu_max;

        check(device);
        //chat(device); // for some output

    }


};