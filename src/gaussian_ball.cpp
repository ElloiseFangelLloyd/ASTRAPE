
#include "../include/gaussian_ball.hpp"

namespace GaussianSetup {

    // Debugger printing function
    GPU_KERNEL void printGrid(unsigned int* grid) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        int z = blockIdx.z * blockDim.z + threadIdx.z;

        int Nx = InitConditions::sizex;
        int Ny = InitConditions::sizey;
        int Nz = InitConditions::sizez;

        if (x < Nx && y < Ny && z < Nz) {
            int index = x + Nx * (y + Ny * z);
            if (grid[index] != 0)
                printf("Gridcell [%d %d %d] has the value %d!\n", x, y, z, grid[index]);
        }
    }

    GPU_HOST GPU_DEVICE float cutoffDistance() {

        float volume = InitConditions::l_x * InitConditions::l_y * InitConditions::l_z;
        float dr = (1./sqrt(3)) * InitConditions::lambda * sqrt(log(InitConditions::density * volume));
        return dr;

    }

    GPU_HOST GPU_DEVICE void cutoffCoords(int start[], int end[], float start_positions[], float end_positions[]) {

        float dr = cutoffDistance();
        gridPos(start, start_positions);
        gridPos(end, end_positions);

    }

    GPU_HOST GPU_DEVICE void cutoffPosition(float start[], float end[]) {

        float origo[3] = {
            InitConditions::l_x / 2,
            InitConditions::l_y / 2,
            InitConditions::l_z / 2
        };

        float dr = cutoffDistance();

        start[0] = origo[0] - dr;
        start[1] = origo[1] - dr;
        start[2] = origo[2] - dr;

        end[0] = origo[0] + dr;
        end[1] = origo[1] + dr;
        end[2] = origo[2] + dr;
        
    }

    GPU_HOST GPU_DEVICE double euclideanDist(double position[]) {
        float origo[3] = {
            InitConditions::l_x / 2,
            InitConditions::l_y / 2,
            InitConditions::l_z / 2
        };

        double rvec[3] = {
            position[0] - origo[0],
            position[1] - origo[1],
            position[2] - origo[2]
        };

        return magnitude(rvec[0], rvec[1], rvec[2]);
    }

    GPU_KERNEL void wipeGrid(unsigned int* grid) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        int z = blockIdx.z * blockDim.z + threadIdx.z;

        int Nx = InitConditions::sizex;
        int Ny = InitConditions::sizey;
        int Nz = InitConditions::sizez;

        if (x < Nx && y < Ny && z < Nz) {
            int index = x + Nx * (y + Ny * z);
            grid[index] = 0;
        }
    }

    GPU_HOST int countValidCells() {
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
        int count = 0;

        for (int i = start_coord[0]; i <= end_coord[0]; i++) {
            for (int j = start_coord[1]; j <= end_coord[1]; j++) {
                for (int k = start_coord[2]; k <= end_coord[2]; k++) {
                    float x = (i + 0.5f) * dx;
                    float y = (j + 0.5f) * dx;
                    float z = (k + 0.5f) * dx;

                    float dx_ = x - center[0];
                    float dy_ = y - center[1];
                    float dz_ = z - center[2];
                    float r = sqrt(dx_ * dx_ + dy_ * dy_ + dz_ * dz_);

                    if (r <= cutoff) {
                        ++count;
                    }
                }
            }
        }

        return count;
    }

    GPU_DEVICE float evaluateGaussian(float x, float y, float z) {
        
        float cx = InitConditions::l_x / 2;
        float cy = InitConditions::l_y / 2;
        float cz = InitConditions::l_z / 2;

        float dx = x - cx;
        float dy = y - cy;
        float dz = z - cz;
        float r2 = dx * dx + dy * dy + dz * dz;

        float lambda2 = InitConditions::lambda * InitConditions::lambda;
        float norm = InitConditions::density;  // peak density

        return norm * expf(-r2 / lambda2);
    }






}