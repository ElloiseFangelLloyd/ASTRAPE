#pragma once
#include "../backend.hpp"
#include "cell.hpp"
#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <utility>

using namespace std;

// Helper functions for debug and general printout during resampling
// Some are for debugging

namespace ResamplePrint {
    
    GPU_HOST void density(int rank, int owner_rank, int cell_id, double local_max_density, 
        double max_density, vector<int> local_cell_counts, 
        vector<uint64_t> local_cell_weights) {

        std::cout << "Local max density: " << local_max_density
                << " of rank: " << rank 
                << " cell population: " << local_cell_counts[cell_id]
                << " and comp. weight of that cell is " 
                << local_cell_weights[cell_id] << std::endl;

        // uint64_t cell_weight;
        if (rank == owner_rank) {
            std::cout << " -------------------------------" << std::endl;
            std::cout << "Global max density: " << max_density
                    << " found on rank: " << owner_rank 
                    << " cell population: " << local_cell_counts[cell_id]
                    << " and comp. weight of that cell is " 
                    << local_cell_weights[cell_id] << std::endl;
            std::cout << " -------------------------------" << std::endl;

        }
    }

    GPU_HOST void cells(Cell* cells, int ncell, int rank, size_t n) {

        cout << " ---------------------------------- " << endl;
        printf("Rank %d owns %zu particles and %d cells to be resampled! \n", rank, n, ncell);

        for (int i = 0; i < ncell; i++) {
            if (cells[i].count == 0) continue; 
            
            cout << "Rank: " << rank
                    << ", Cell ID: " << cells[i].id
                    << ", Count: " << cells[i].count
                    << ", Particle Indices: [";
            for (int j = 0; j < cells[i].count; j++) {
                cout << cells[i].particle_indices[j];
                if (j < cells[i].count - 1) cout << ", ";
            }
            cout << "]\n";

        }
        cout << " ---------------------------------- " << endl;

    }


    GPU_KERNEL void base_params(ElectronDataPtrs data, size_t length) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= length) return;

        printf("Particle %d has pos [%f %f %f] and vel [%f %f %f] \n", i, 
            data.x[i], data.y[i], data.z[i], data.vx[i], data.vy[i], data.vz[i]);
    }

    GPU_KERNEL void energy_kernel(ElectronDataPtrs data, size_t i, int cell_idx) {


        printf("Particle %zu in cell %d has vel [%f %f %f], energy %f and weight %lu \n", i, cell_idx,
            data.vx[i], data.vy[i], data.vz[i], v2en(data.vx[i], data.vy[i], data.vz[i]) / constants::electron_volt, data.weight[i]);
    }

    GPU_HOST void cell_energy(ElectronDataPtrs data, Cell* local_selected_cells, 
        int local_ncell) {
        
        for (int i = 0; i < 10; i++) {
            // printf("Printing data for cell %d with start %zu and stop %zu...\n", 
            //     local_selected_cells[i].id, local_selected_cells[i].start, 
            //     local_selected_cells[i].stop);
            size_t start = local_selected_cells[i].start;
            size_t stop = local_selected_cells[i].stop;

            for (size_t j = start; j < stop; j++) {
                energy_kernel<<<1,1>>>(data, j, i);
            }
        }
    }


    GPU_HOST void rank_assignments(const vector<pair<int, int>>& ranges) {
        for (size_t rank = 0; rank < ranges.size(); ++rank) {
            int start = ranges[rank].first;
            int end = ranges[rank].second;
            if (start == end) {
                cout << "Rank " << rank << ": (no blocks assigned)" << endl;
            } else {
                cout << "Rank " << rank << ": " << start << "-" << (end - 1) << endl;
            }
        }
    }



    GPU_HOST void domain_split(const vector<pair<int, int>>& splits, int total_blocks, bool vertical = false) {
        vector<int> block_owner(total_blocks, -1);
        for (size_t rank = 0; rank < splits.size(); rank++) {
            for (int b = splits[rank].first; b < splits[rank].second; b++) {
                block_owner[b] = static_cast<int>(rank);
            }
        }

        if (vertical) {
            cout << "\n=== Domain Layout ===\n\n";
            cout << "Block | RankBar\n";
            cout << "------+--------\n";

            for (int b = 0; b < total_blocks; b++) {
                int rank = block_owner[b];
                bool is_start = (b == 0 || block_owner[b] != block_owner[b - 1]);
                bool is_end = (b == total_blocks - 1 || block_owner[b] != block_owner[b + 1]);

                cout << setw(5) << b << " | ";

                if (is_start && is_end) {
                    cout << "│ Rank " << rank;
                } else if (is_start) {
                    cout << "┌──────";
                } else if (is_end) {
                    cout << "└─ Rank " << rank;
                } else {
                    cout << "│";
                }

                cout << "\n";
            }
        } else {
            cout << "\n=== Domain Layout ===\n\n";
            cout << "Rank  | Domain Slice\n";
            cout << "------+--------------------------------------------------\n";

            for (size_t rank = 0; rank < splits.size(); rank++) {
                int start = splits[rank].first;
                int end = splits[rank].second;
                int width = end - start;

                cout << setw(5) << rank << " | ";

                // Fill up to start with spaces
                cout << string(start, ' ');

                if (width == 1) {
                    cout << "│";
                } else {
                    cout << "┌" << string(width - 2, '-') << "┐";
                }

                cout << "\n";
            }

            // Optional: add a ruler line
            cout << "\n       ";
            for (int b = 0; b < total_blocks; b++) {
                if (b % 10 == 0)
                    cout << '|';
                else
                    cout << '.';
            }
            cout << "\n       ";
            for (int b = 0; b < total_blocks; b += 10) {
                cout << setw(10) << b;
            }
            cout << "\n";
        }
    }

    // Only call for small particle counts (!!!)
    GPU_HOST void statuses(ElectronDataPtrs data, size_t max, int rank) {

        bool* h_alive = new bool[max];
        uint64_t* h_weight = new uint64_t[max];
        double* h_pos = new double[max];

        GPU_MEMCPY_D2H_ASYNC(h_alive, data.alive, max * sizeof(bool));
        GPU_MEMCPY_D2H_ASYNC(h_weight, data.weight, max * sizeof(uint64_t));
        GPU_MEMCPY_D2H_ASYNC(h_pos, data.x, max * sizeof(double));
        GPU_DEVICE_SYNCHRONIZE();

        printf("After shuffle!\n");
        printf("--------------------------------");
        for (int i = 0; i < max; i++) {
            printf("Rank %d: particle %d: weight %lu. Live: %d and z-pos [%f]\n", rank, i, h_weight[i], h_alive[i], h_pos[i]);
        }
        printf("--------------------------------");
    }

    GPU_HOST void population (size_t* n, size_t final_n, int rank, int num_ranks) {
        size_t global_initial_n = 0;
        MPI_Allreduce(n, &global_initial_n, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        size_t global_final_n = 0;
        MPI_Allreduce(&final_n, &global_final_n, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

        if (rank == 0) printf("Total population was %zu distributed across %d ranks. After resample, new population is %zu.\n",
        global_initial_n, num_ranks, global_final_n);
    }

    GPU_KERNEL void checker_kernel (ElectronDataPtrs data, size_t max, 
        int rank, bool& kill) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= max) return;

        double en = v2en(data.vx[i], data.vy[i], data.vz[i]) / constants::electron_volt;

        if (en > 200) {

            printf("Got high-energy electron (energy %f eV) on rank %d. Index: %d, pos [%f, %f, %f], vel [%f, %f, %f], E [%f, %f, %f], live %d, remtime %g, w %lu. \n", 
                en, rank, i, data.x[i], data.y[i], data.z[i], data.vx[i], data.vy[i], data.vz[i], 
                data.Ex[i], data.Ey[i], data.Ez[i], data.alive[i], data.remaining_time[i], data.weight[i]);
            
            if (en > 1000) kill = true;
        }
    }

    GPU_HOST void checker (ElectronDataPtrs data, size_t max, int rank) {

        bool kill = false; 
        bool* d_kill = static_cast<bool*>(GPU_MALLOC(sizeof(bool)));
        GPU_MEMSET(d_kill, 0, sizeof(bool));

        auto cfg = make_launch_1d(max);
        GPU_LAUNCH_KERNEL(checker_kernel, cfg.grid, cfg.block, cfg.shmem, 0, 
            data, max, rank, *d_kill);
        GPU_DEVICE_SYNCHRONIZE();

        GPU_MEMCPY_D2H_ASYNC(&kill, d_kill, sizeof(bool));
        GPU_DEVICE_SYNCHRONIZE();
        

        if (kill) assert(!"Energy weirdness!");
       


    }

}
