
#pragma once

#include <cmath>
#include <cassert>
#include <cstdio>
#include <iostream>
#include "backend.hpp"
#include "init_conditions.hpp"
#include "constants.hpp"
#include "basic.hpp"
#include "random.hpp"

using namespace gpu;

namespace GaussianSetup {
   
    template<class T>
    inline GPU_HOST GPU_DEVICE void gridPos(int grid[], T physical[]) {

        T delta = static_cast<T>(InitConditions::grid_delta);
        int ix = static_cast<int>(floor(physical[0] / delta));
        int iy = static_cast<int>(floor(physical[1] / delta));
        int iz = static_cast<int>(floor(physical[2] / delta));

        grid[0] = min(max(ix, 0), InitConditions::sizex - 1);
        grid[1] = min(max(iy, 0), InitConditions::sizey - 1);
        grid[2] = min(max(iz, 0), InitConditions::sizez - 1);
        
    }


    GPU_HOST GPU_DEVICE float cutoffDistance();

    GPU_HOST GPU_DEVICE void cutoffCoords(int start[], int end[], float start_positions[], float end_positions[]);

    GPU_HOST GPU_DEVICE void cutoffPosition(float start[], float end[]);

    GPU_HOST int countValidCells();

    GPU_HOST GPU_DEVICE double euclideanDist(double position[]);

    GPU_KERNEL void wipeGrid(unsigned int* grid);

    GPU_KERNEL void printGrid(unsigned int* grid);

    GPU_DEVICE float evaluateGaussian(float x, float y, float z);


    template<class T>
    GPU_KERNEL void placeParticlesInBall(T data, int* counter,
                                        float dx, float cutoff,
                                        int start_x, int end_x,
                                        int start_y, int end_y,
                                        int start_z, int end_z) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int j = blockIdx.y * blockDim.y + threadIdx.y;
        int k = blockIdx.z * blockDim.z + threadIdx.z;


        int gx = i + start_x;
        int gy = j + start_y;
        int gz = k + start_z;

        // Correct bounds check
        if (gx > end_x || gy > end_y || gz > end_z) return;

        double x = (gx + 0.5) * static_cast<double>(dx);
        double y = (gy + 0.5) * static_cast<double>(dx);
        double z = (gz + 0.5) * static_cast<double>(dx);

        double cx = InitConditions::l_x / 2.0;
        double cy = InitConditions::l_y / 2.0;
        double cz = InitConditions::l_z / 2.0;

        double dx_ = x - cx;
        double dy_ = y - cy;
        double dz_ = z - cz;
        double r = sqrt(dx_ * dx_ + dy_ * dy_ + dz_ * dz_);


        if (r <= cutoff + 1e-6f) {
            int index = atomicAdd(counter, 1);
            data.x[index] = x;
            data.y[index] = y;
            data.z[index] = z;
        }
    }

    template<class T>
    GPU_HOST inline int makeBall(T data) {

        int* d_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        int h_count = 0;

        float start_pos[3], end_pos[3];
        cutoffPosition(start_pos, end_pos);

        int start_coord[3], end_coord[3];
        gridPos(start_coord, start_pos);
        gridPos(end_coord, end_pos);

        float dx = InitConditions::grid_delta;
        float center[3] = {
            InitConditions::l_x / 2,
            InitConditions::l_y / 2,
            InitConditions::l_z / 2
        };

        float cutoff = cutoffDistance();

        GPU_MEMSET(d_counter, 0, sizeof(int));

        // Get kernel launch params
        int range_x = end_coord[0] - start_coord[0] + 1;
        int range_y = end_coord[1] - start_coord[1] + 1;
        int range_z = end_coord[2] - start_coord[2] + 1;

        dim3 blockDim(4, 16, 4);
        dim3 gridDim(
            (range_x + blockDim.x - 1) / blockDim.x,
            (range_y + blockDim.y - 1) / blockDim.y,
            (range_z + blockDim.z - 1) / blockDim.z
        );

        GPU_LAUNCH_KERNEL(placeParticlesInBall, gridDim, blockDim, 0, 0, 
            data, d_counter, dx, cutoff, 
            start_coord[0], end_coord[0],
            start_coord[1], end_coord[1],
            start_coord[2], end_coord[2]);

        // Copy final count back 
        GPU_MEMCPY_D2H_ASYNC(&h_count, d_counter, sizeof(int));
        GPU_FREE(d_counter);

        return h_count; // Returns the final particle count
    }


    template<class T>
    GPU_KERNEL void assignGaussianWeights(T data, size_t* n, int nrank) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < *n) {

            double x = data.x[i];
            double y = data.y[i];
            double z = data.z[i];

            double weight = evaluateGaussian(x, y, z) * InitConditions::grid_cell_volume;

            data.weight[i] = static_cast<uint64_t>(weight / nrank); 
            data.alive[i] = true;


            if (data.weight[i] < 1) {
                data.alive[i] = false;
                data.weight[i] = 0;
                

            }
        }
    }






}