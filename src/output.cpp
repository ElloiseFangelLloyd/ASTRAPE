#include "../include/output.hpp"

using namespace std;

namespace WriteOut {

    // Calculate other swarm data (compound things)
    // Data is already weighted upon calling this func
    // Need to remove weights or else get factor w**2
    GPU_KERNEL void calcSwarm(ElectronDataPtrs data, double* energy_arr, double* x2_arr, double* y2_arr, double* z2_arr, 
        double* x_vx_arr, double* y_vy_arr, double* z_vz_arr, size_t n) {

        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {


            if (data.alive[idx]) {
                
                double w = static_cast<double>(data.weight[idx]);
                assert(w > 0 && "Got negative weight values in a live particle!");
                assert(!isnan(w) && "Got NaN weight values in a live particle!");
                

                double x = data.x[idx] / w;
                double y = data.y[idx] / w;
                double z = data.z[idx] / w;

                double vx = data.vx[idx] / w;
                double vy = data.vy[idx] / w;
                double vz = data.vz[idx] / w;
                
                
                x_vx_arr[idx] = w * x * vx;  
                y_vy_arr[idx] = w * y * vy;
                z_vz_arr[idx] = w * z * vz;

                x2_arr[idx] = x * x * w;
                y2_arr[idx] = y * y * w;
                z2_arr[idx] = z * z * w;

                energy_arr[idx] = v2en(vx, vy, vz) / constants::electron_volt;

                energy_arr[idx] *= w;

            }


        } 
    }


    // Get sums in order to compute averages
    GPU_HOST void computeSums(ElectronDataPtrs data, size_t electron_count, double* energy, double* x, double* y, double* z, 
        double* vx, double* vy, double* vz, double* x2, double* y2, double* z2, 
        double* xvx, double* yvy, double* zvz) {

        auto cfg = make_launch_1d(electron_count); 
        cfg.shmem = cfg.block.x * sizeof(double);  // force shared memory for reductions


        // Allocate arrays for calculated data
        double* energy_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));
        double* x2_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));
        double* y2_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));
        double* z2_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));
        double* x_vx_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));
        double* y_vy_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));
        double* z_vz_arr = static_cast<double*>(GPU_MALLOC(electron_count * sizeof(double)));

        GPU_LAUNCH_KERNEL(calcSwarm, cfg.grid, cfg.block, cfg.shmem, 0, data, energy_arr, x2_arr, y2_arr, z2_arr, 
            x_vx_arr, y_vy_arr, z_vz_arr, electron_count);
        
        int gridsize = cfg.grid.x;  // as grid is 1d

        // Allocate block-level arrays
        double* block_energy = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_x = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_y = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_z = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_vx = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_vy = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_vz = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_x2 = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_y2 = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_z2 = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_xvx = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_yvy = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));
        double* block_zvz = static_cast<double*>(GPU_MALLOC(gridsize * sizeof(double)));

        // Set block-level arrays to zero for reduction
        GPU_MEMSET(block_energy, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_x, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_y, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_z, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_vx, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_vy, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_vz, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_xvx, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_yvy, 0, gridsize * sizeof(double));
        GPU_MEMSET(block_zvz, 0, gridsize * sizeof(double));

        // Create streams for the reduction
        Stream s0 = GPU_MAKE_STREAM();
        Stream s1 = GPU_MAKE_STREAM();
        Stream s2 = GPU_MAKE_STREAM();
        Stream s3 = GPU_MAKE_STREAM();
        Stream s4 = GPU_MAKE_STREAM();
        Stream s5 = GPU_MAKE_STREAM();
        Stream s6 = GPU_MAKE_STREAM();
        Stream s7 = GPU_MAKE_STREAM();
        Stream s8 = GPU_MAKE_STREAM();
        Stream s9 = GPU_MAKE_STREAM();
        Stream s10 = GPU_MAKE_STREAM();
        Stream s11 = GPU_MAKE_STREAM();
        Stream s12 = GPU_MAKE_STREAM();

        // Reduce each data param first on a block level
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s0, energy_arr, electron_count, block_energy);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s1, data.x, electron_count, block_x);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s2, data.y, electron_count, block_y);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s3, data.z, electron_count, block_z);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s4, data.vx, electron_count, block_vx);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s5, data.vy, electron_count, block_vy);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s6, data.vz, electron_count, block_vz);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s7, x2_arr, electron_count, block_x2);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s8, y2_arr, electron_count, block_y2);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s9, z2_arr, electron_count, block_z2);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s10, x_vx_arr, electron_count, block_xvx);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s11, y_vy_arr, electron_count, block_yvy);
        GPU_LAUNCH_KERNEL(reduceToBlock<double>, cfg.grid, cfg.block, cfg.shmem, s12, z_vz_arr, electron_count, block_zvz);

        // Reduce each data param on grid level (final)
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s0, block_energy, gridsize, energy);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s1, block_x, gridsize, x);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s2, block_y, gridsize, y);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s3, block_z, gridsize, z);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s4, block_vx, gridsize, vx);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s5, block_vy, gridsize, vy);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s6, block_vz, gridsize, vz);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s7, block_x2, gridsize, x2);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s8, block_y2, gridsize, y2);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s9, block_z2, gridsize, z2);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s10, block_xvx, gridsize, xvx);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s11, block_yvy, gridsize, yvy);
        GPU_LAUNCH_KERNEL(reduceToGrid<double>, 1, cfg.block, cfg.shmem, s12, block_zvz, gridsize, zvz);

        GPU_DEVICE_SYNCHRONIZE();
        
        // No longer need the streams
        GPU_DESTROY_STREAM(s0);
        GPU_DESTROY_STREAM(s1);
        GPU_DESTROY_STREAM(s2);
        GPU_DESTROY_STREAM(s3);
        GPU_DESTROY_STREAM(s4);
        GPU_DESTROY_STREAM(s5);
        GPU_DESTROY_STREAM(s6);
        GPU_DESTROY_STREAM(s7);
        GPU_DESTROY_STREAM(s8);
        GPU_DESTROY_STREAM(s9);
        GPU_DESTROY_STREAM(s10);
        GPU_DESTROY_STREAM(s11);
        GPU_DESTROY_STREAM(s12);

        // Cleanup reduction memory
        GPU_FREE(energy_arr);
        GPU_FREE(x2_arr); GPU_FREE(y2_arr); GPU_FREE(z2_arr);
        GPU_FREE(x_vx_arr); GPU_FREE(y_vy_arr); GPU_FREE(z_vz_arr);
        GPU_FREE(block_energy);
        GPU_FREE(block_x); GPU_FREE(block_y); GPU_FREE(block_z);
        GPU_FREE(block_x2); GPU_FREE(block_y2); GPU_FREE(block_z2);
        GPU_FREE(block_vx); GPU_FREE(block_vy); GPU_FREE(block_vz);
        GPU_FREE(block_xvx); GPU_FREE(block_yvy); GPU_FREE(block_zvz);


    }

    GPU_HOST ParticleDataFlat makeOutputData(ElectronDataPtrs data, size_t electron_count) {

        // Create host data values
        double energy = 0, x = 0, y = 0, z = 0;
        double vx = 0, vy = 0, vz = 0;
        double x2 = 0, y2 = 0, z2 = 0;
        double xvx = 0, yvy = 0, zvz = 0;

        // Create device data 
        double* d_energy = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_x = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_y = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_z = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_vx = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_vy = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_vz = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_x2 = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_y2 = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_z2 = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_xvx = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_yvy = static_cast<double*>(GPU_MALLOC(sizeof(double)));
        double* d_zvz = static_cast<double*>(GPU_MALLOC(sizeof(double)));

        // Copy data to device (to zero the values)
        GPU_MEMCPY_H2D_ASYNC(d_energy, &energy, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_x, &x, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_y, &y, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_z, &z, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_vx, &vx, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_vy, &vy, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_vz, &vz, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_x2, &x2, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_y2, &y2, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_z2, &z2, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_xvx, &xvx, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_yvy, &yvy, sizeof(double));
        GPU_MEMCPY_H2D_ASYNC(d_zvz, &zvz, sizeof(double));

        GPU_DEVICE_SYNCHRONIZE();

        // Get the sums
        computeSums(data, electron_count, d_energy, d_x, d_y, d_z, d_vx, d_vy, d_vz, d_x2, d_y2, d_z2, d_xvx, d_yvy, d_zvz);

        // Copy data to host
        GPU_MEMCPY_D2H_ASYNC(&energy, d_energy, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&x, d_x, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&y, d_y, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&z, d_z, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&vx, d_vx, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&vy, d_vy, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&vz, d_vz, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&x2, d_x2, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&y2, d_y2, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&z2, d_z2, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&xvx, d_xvx, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&yvy, d_yvy, sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(&zvz, d_zvz, sizeof(double));

        GPU_DEVICE_SYNCHRONIZE();

        // Cleanup
        GPU_FREE(d_energy);
        GPU_FREE(d_x);  GPU_FREE(d_y);  GPU_FREE(d_z);
        GPU_FREE(d_vx);  GPU_FREE(d_vy);  GPU_FREE(d_vz);
        GPU_FREE(d_x2);  GPU_FREE(d_y2);  GPU_FREE(d_z2);
        GPU_FREE(d_xvx);  GPU_FREE(d_yvy);  GPU_FREE(d_zvz);

        // Set the host data onto the struct
        ParticleDataFlat Output;

        Output.energy = energy;
        Output.x = x;
        Output.y = y;
        Output.z = z;

        Output.vx = vx;
        Output.vy = vy;
        Output.vz = vz;

        Output.x2 = x2;
        Output.y2 = y2;
        Output.z2 = z2;

        Output.x_vx = xvx;
        Output.y_vy = yvy;
        Output.z_vz = zvz;
        

        // Deal with counters later, since we need
        // data from multiple ranks

        return Output;
    }

    // Get total sums across all ranks
    GPU_HOST ParticleDataFlat runParticleReduction(ParticleDataFlat local_data)  {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        ParticleDataFlat global_data;

        double local[13];
        double global[13] = {0};

        local[0] = local_data.energy;

        local[1] = local_data.x;
        local[2] = local_data.y;
        local[3] = local_data.z;

        local[4] = local_data.vx;
        local[5] = local_data.vy;
        local[6] = local_data.vz;

        local[7] = local_data.x2;
        local[8] = local_data.y2;
        local[9] = local_data.z2;

        local[10] = local_data.x_vx;
        local[11] = local_data.y_vy;
        local[12] = local_data.z_vz;

        MPI_Reduce(&local, &global, 13, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        global_data.energy = global[0];

        global_data.x = global[1];
        global_data.y = global[2];
        global_data.z = global[3];

        global_data.vx = global[4];
        global_data.vy = global[5];
        global_data.vz = global[6];

        global_data.x2 = global[7];
        global_data.y2 = global[8];
        global_data.z2 = global[9];

        global_data.x_vx = global[10];
        global_data.y_vy = global[11];
        global_data.z_vz = global[12];

        return global_data;
    }

    // Assign particle weights onto data
    GPU_KERNEL void weight_kernel (ElectronDataPtrs data, size_t n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        
        if (data.alive[i]) {
            
            double weight = static_cast<double>(data.weight[i]);
            if (weight <= 0) printf("Particle %d got weight %f and w %lu! Position is [%f %f %f] and live %d. \n", i, weight, data.weight[i], data.x[i], data.y[i], data.z[i], data.alive[i]);
            assert(weight > 0 && "Got unphysical weight values in a live particle!");

            data.x[i] *= weight;
            data.y[i] *= weight;
            data.z[i] *= weight;

            data.vx[i] *= weight;
            data.vy[i] *= weight;
            data.vz[i] *= weight;

        }

    }

    // Remove particle weights
    GPU_KERNEL void deweight_kernel (ElectronDataPtrs data, size_t n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        if (data.alive[i]) {
            
            double weight = static_cast<double>(data.weight[i]);
            assert(weight > 0 && "Got unphysical weight values in a live particle!");

            data.x[i] /= weight;
            data.y[i] /= weight;
            data.z[i] /= weight;

            data.vx[i] /= weight;
            data.vy[i] /= weight;
            data.vz[i] /= weight;

        }


    }

    GPU_HOST void assignWeights (ElectronDataPtrs data, size_t n) {

        auto cfg = make_launch_1d(n);
        GPU_LAUNCH_KERNEL(weight_kernel, cfg.grid, cfg.block, cfg.shmem, 0, data, n);

    }

    GPU_HOST void removeWeights (ElectronDataPtrs data, size_t n) {

        auto cfg = make_launch_1d(n);
        GPU_LAUNCH_KERNEL(deweight_kernel, cfg.grid, cfg.block, cfg.shmem, 0, data, n);

    }

    GPU_KERNEL void atomicCount (uint64_t* data, size_t n, unsigned long long* 
        sum) {

        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        if (data[i] > 0) GPU_ATOMIC_ADD_LONG(sum, data[i]);


    }

    GPU_HOST uint64_t calcTotalWeight(uint64_t* d_weights, size_t n) {

        //auto cfg = make_launch_1d(n);
        // cfg.shmem = cfg.block.x * sizeof(uint64_t);  // force shared mem size for reduction

        // // Allocate memory for intermediate and final results
        // uint64_t* d_block_sums = static_cast<uint64_t*>(GPU_MALLOC(sizeof(uint64_t)));

        // // First reduction: reduce input to block-level sums
        // GPU_LAUNCH_KERNEL(reduceToBlock<uint64_t>, cfg.grid, cfg.block, cfg.shmem, 0, d_weights, n, d_block_sums);
        // GPU_DEVICE_SYNCHRONIZE();
    
        // // Allocate memory for final result
        // uint64_t* d_final_sum = static_cast<uint64_t*>(GPU_MALLOC(sizeof(uint64_t)));
    
        // // Second reduction: use reduceToGrid to sum block-level results
        // GPU_LAUNCH_KERNEL(reduceToGrid<uint64_t>, 1, cfg.block, cfg.shmem, 0, d_block_sums, cfg.grid.x, d_final_sum);
        // GPU_DEVICE_SYNCHRONIZE();

        // // Copy result back to host
        // uint64_t h_weight = 0;
        // GPU_MEMCPY_D2H_ASYNC(&h_weight, d_final_sum, sizeof(uint64_t));

        // // Free device memory
        // GPU_FREE(d_block_sums);   GPU_FREE(d_final_sum);

        auto cfg = make_launch_1d(n);
        unsigned long long* d_sum = static_cast<unsigned long long*>(GPU_MALLOC(sizeof(unsigned long long)));
        unsigned long long h_weight = 0; 
        GPU_MEMCPY_H2D_ASYNC(d_sum, &h_weight, sizeof(unsigned long long));

        GPU_LAUNCH_KERNEL(atomicCount, cfg.grid, cfg.block, cfg.shmem, 0, d_weights, n, d_sum);
        GPU_DEVICE_SYNCHRONIZE();
        GPU_MEMCPY_D2H_ASYNC(&h_weight, d_sum, sizeof(unsigned long long));
        GPU_DEVICE_SYNCHRONIZE();
        // Perform MPI reduction to get global weight
        uint64_t global_weight = 0;
        MPI_Allreduce(&h_weight, &global_weight, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);

        // printf("Got total weight of %lu for population %zu. Total global weight is: %lu\n", 
        //        h_weight, n, global_weight);

        return global_weight;
    }



    GPU_HOST void generateParticleOutput(ParticleDataFlat Output, std::ofstream &OutFile, double simulation_time, double poisson_timestep, size_t electron_count) {
        // Full double precision throughout: transport postprocessing takes
        // differences such as <z2> - <z>^2 and time derivatives of them, which
        // need ~15 significant digits (fixed-point with 6 decimals gave only
        // 1-2 significant digits for <x2> in metres^2).
        OutFile << std::scientific << std::setprecision(15);
        OutFile << simulation_time << " ";

        OutFile << electron_count << " " << Output.energy << " "
                << Output.x << " " << Output.y << " " << Output.z << " "
                << Output.x2 << " " << Output.y2 << " " << Output.z2 << " "
                << Output.vx << " " << Output.vy << " " << Output.vz << " "
                << Output.x_vx << " " << Output.y_vy << " " << Output.z_vz << " "
                << Output.attached << " " << Output.generated << " "
                << Output.weighted_n << " " << Output.ionised_w << " "
                << Output.photoionised_w << " " << Output.attached_w << std::endl;
    }

    GPU_HOST double swarmData(ElectronDataPtrs data, size_t local_n, size_t global_n, int master, 
            ofstream& outfile, double current_time, CollisionCounters* ctrs, double poisson_time) {

        
        int rank, num_ranks;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

        bool is_master = rank == master;
        
        // For weighted output, just multiply on the weight
        assignWeights(data, local_n);

        // Make the data object
        ParticleDataFlat swarm_local{};
        swarm_local = makeOutputData(data, local_n);  

        // Fill with data
        ParticleDataFlat result = runParticleReduction(swarm_local);

        // Get collisioncounter results from all ranks
        size_t global_ion = 0;  size_t global_att = 0;
        MPI_Reduce(&(ctrs->generated), &global_ion, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&(ctrs->attached), &global_att, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        // Weighted (physical) event counts for transport data
        size_t global_ion_w = 0;  size_t global_photo_w = 0;  size_t global_att_w = 0;
        MPI_Reduce(&(ctrs->ionised_w), &global_ion_w, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&(ctrs->photoionised_w), &global_photo_w, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&(ctrs->attached_w), &global_att_w, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        // Divide by total weight to compute averages (only on the master)
        uint64_t weighted_n = calcTotalWeight(data.weight, local_n);

        if (is_master) {
            getAverage<uint64_t>(result, weighted_n);
            result.generated = global_ion;
            result.attached = global_att;
            result.weighted_n = weighted_n;
            result.ionised_w = global_ion_w;
            result.photoionised_w = global_photo_w;
            result.attached_w = global_att_w;
            generateParticleOutput(result, outfile, current_time, poisson_time, global_n);
            printf("At time %g, simulating %zu particles representing %zu! \n", current_time, global_n, weighted_n);
            
        }

        // Divide by the weight again afterwards to remove
        removeWeights(data, local_n);

        // Return the avg velocity so we can calculate timestep
        double v = result.vz;
        MPI_Bcast(&v, 1, MPI_DOUBLE, master, MPI_COMM_WORLD);
        
        // Reset counters to zero for next timestep
        GPU_MEMSET(&(ctrs->generated), 0, sizeof(size_t));
        GPU_MEMSET(&(ctrs->attached), 0, sizeof(size_t));
        GPU_MEMSET(&(ctrs->ionised_w), 0, sizeof(size_t));
        GPU_MEMSET(&(ctrs->photoionised_w), 0, sizeof(size_t));
        GPU_MEMSET(&(ctrs->attached_w), 0, sizeof(size_t));

        return v;

    }

    // Writes out some timings etc.
    GPU_HOST void logPerformance(double t1, double t2, size_t local_N, int master) {
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        double runtime = t2 - t1;
        double avg_runtime = 0.0;

        // Compute average runtime across all processes
        MPI_Allreduce(&runtime, &avg_runtime, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        avg_runtime /= size;

        std::vector<double> all_runtimes;
        std::vector<size_t> all_N;

        if (rank == master) {
            all_runtimes.resize(size);
            all_N.resize(size);
        }

        MPI_Gather(&runtime, 1, MPI_DOUBLE, all_runtimes.data(), 1, MPI_DOUBLE, master, MPI_COMM_WORLD);
        MPI_Gather(&local_N, 1, MPI_UNSIGNED_LONG, all_N.data(), 1, MPI_UNSIGNED_LONG, master, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == master) {
            // Write detailed performance data
            std::ofstream out("../performance.txt", std::ios_base::app);
            if (!out.is_open()) {
                std::cerr << "Error opening performance file" << std::endl;
            } else {
                out << "Rank    Final N    Runtime [s]" << std::endl;
                for (int i = 0; i < size; i++) {
                    out << i << "    " << all_N[i] << "    " << all_runtimes[i] << std::endl;
                }
                out << "Avg runtime was " << avg_runtime << std::endl;
                out.close();
            }

            // Write condensed performance summary
            std::ofstream condensed("../condensed.txt", std::ios_base::app);
            if (!condensed.is_open()) {
                std::cerr << "Error opening condensed perf file" << std::endl;
            } else {
                condensed << size << " " << avg_runtime << std::endl;
                condensed.close();
            }
        }
    }

    // Writes out ALL live particles
    GPU_HOST void binaryParticleData(const ElectronSystem& electrons, double simulation_time) {
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        size_t num_particles = *(electrons.n);

        std::ostringstream filename_stream;
        filename_stream << "../output/binary/particle/particle_data_"
                        << std::scientific << std::setprecision(3)
                        << simulation_time << ".bin";

        std::string output_file = filename_stream.str();

        // Allocate host memory
        std::vector<ParticleOutput> host_particles(num_particles);

        // Temporary host buffers
        std::vector<double> x(num_particles), y(num_particles), z(num_particles);
        std::vector<double> vx(num_particles), vy(num_particles), vz(num_particles);
        std::vector<double> Ex(num_particles), Ey(num_particles), Ez(num_particles);
        std::vector<uint64_t> weight(num_particles);

        // Copy particle data to host
        GPU_MEMCPY_D2H_ASYNC(x.data(), electrons.data.x, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(y.data(), electrons.data.y, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(z.data(), electrons.data.z, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(vx.data(), electrons.data.vx, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(vy.data(), electrons.data.vy, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(vz.data(), electrons.data.vz, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(Ex.data(), electrons.data.Ex, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(Ey.data(), electrons.data.Ey, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(Ez.data(), electrons.data.Ez, num_particles * sizeof(double));
        GPU_MEMCPY_D2H_ASYNC(weight.data(), electrons.data.weight, num_particles * sizeof(uint64_t));

        GPU_DEVICE_SYNCHRONIZE();   // maybe overkill

        // Fill output struct
        for (size_t i = 0; i < num_particles; i++) {
            host_particles[i] = {
                x[i], y[i], z[i],
                vx[i], vy[i], vz[i],
                Ex[i], Ey[i], Ez[i],
                weight[i]
            };
        }

        // --- MPI I/O Parallel Write ---
        std::vector<size_t> counts(size);
        MPI_Allgather(&num_particles, 1, MPI_UNSIGNED_LONG_LONG,
                    counts.data(), 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);

        std::vector<MPI_Offset> displacements(size, 0);
        for (int i = 1; i < size; i++) {
            displacements[i] = displacements[i - 1] + counts[i - 1];
        }

        MPI_Offset local_offset = displacements[rank] * sizeof(ParticleOutput);
        MPI_Offset header_size = sizeof(double) + sizeof(size_t);
        size_t total_particles = 0;
        for (auto c : counts) total_particles += c;

        MPI_File fh;
        MPI_File_open(MPI_COMM_WORLD, output_file.c_str(),
                    MPI_MODE_CREATE | MPI_MODE_WRONLY,
                    MPI_INFO_NULL, &fh);

        if (rank == 0) {
            MPI_File_write_at(fh, 0, &simulation_time, 1, MPI_DOUBLE, MPI_STATUS_IGNORE);
            MPI_File_write_at(fh, sizeof(double), &total_particles, 1, MPI_UNSIGNED_LONG_LONG, MPI_STATUS_IGNORE);
        }

        MPI_File_write_at(fh, header_size + local_offset,
                        host_particles.data(),
                        num_particles * sizeof(ParticleOutput),
                        MPI_BYTE, MPI_STATUS_IGNORE);

        MPI_File_close(&fh);

        //printf("Rank %d wrote %zu particles to shared file.\n", rank, num_particles);
    }

    // Writes out a subset of particles
    // Chooses them randomly

    GPU_HOST void binaryParticleData(const ElectronSystem& electrons,
        double simulation_time, size_t num_particles_to_output) {

        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        MPI_Datatype MPI_SIZE_T = mpiSize_t();

        size_t num_particles = *(electrons.n);

        // Get total count, put in vector
        std::vector<size_t> counts(size);
        MPI_Allgather(&num_particles, 1, MPI_SIZE_T, counts.data(), 1, MPI_SIZE_T, MPI_COMM_WORLD);
        std::vector<uint64_t> global_displacements(size, 0);

        for (int i = 1; i < size; i++) {
            global_displacements[i] = global_displacements[i - 1] + static_cast<uint64_t>(counts[i - 1]);
        }

        uint64_t total_particles = 0;
        for (auto c : counts) {
            total_particles += static_cast<uint64_t>(c);
        }

        uint64_t requested_output_particles = static_cast<uint64_t>(num_particles_to_output);

        // Check
        uint64_t total_output_particles =
            std::min(requested_output_particles, total_particles);
        // If output everything, just use the base function
        if (total_output_particles == total_particles) {
            binaryParticleData(electrons, simulation_time);
            return;
        }

        std::ostringstream filename_stream;
        filename_stream << "../output/binary/particle/particle_data_"
                        << std::scientific << std::setprecision(3)
                        << simulation_time << ".bin";

        std::string output_file = filename_stream.str();

        // Rank 0 chooses the indices (randomly)
        std::vector<std::vector<uint64_t>> local_indices_for_rank(size);
        std::vector<uint64_t> local_sample_counts(size, 0);

        if (rank == 0) {
            std::unordered_set<uint64_t> selected_indices;
            selected_indices.reserve(static_cast<size_t>(total_output_particles * 1.3));    // for safety

            std::random_device rd;
            std::mt19937_64 rng(rd());

            std::uniform_int_distribution<uint64_t> dist(0, total_particles - 1);

            while (selected_indices.size() < total_output_particles) {
                selected_indices.insert(dist(rng));
            }

            std::vector<uint64_t> sorted_indices(
                selected_indices.begin(),
                selected_indices.end()
            );

            std::sort(sorted_indices.begin(), sorted_indices.end());

            // Assign each selected global index to the rank that owns it.
            for (uint64_t global_index : sorted_indices) {
                auto it = std::upper_bound(
                    global_displacements.begin(),
                    global_displacements.end(),
                    global_index
                );

                int owning_rank = static_cast<int>(it - global_displacements.begin()) - 1;

                if (owning_rank < 0) {
                    owning_rank = 0;
                }

                uint64_t local_index =
                    global_index - global_displacements[owning_rank];

                local_indices_for_rank[owning_rank].push_back(local_index);
            }

            for (int r = 0; r < size; r++) {
                local_sample_counts[r] =
                    static_cast<uint64_t>(local_indices_for_rank[r].size());
            }
        }

        // Send info out to the ranks

        // First counts
        MPI_Bcast(local_sample_counts.data(), size, MPI_SIZE_T,
            0, MPI_COMM_WORLD);

        uint64_t local_sample_count_u64 = local_sample_counts[rank];
        size_t local_sample_count = static_cast<size_t>(local_sample_count_u64);

        //  Now indices
        std::vector<uint64_t> send_buffer;
        std::vector<int> send_counts(size, 0);
        std::vector<int> send_displacements(size, 0);

        if (rank == 0) {
            uint64_t running_offset = 0;

            for (int r = 0; r < size; r++) {
                send_counts[r] = static_cast<int>(local_indices_for_rank[r].size());

                send_displacements[r] = static_cast<int>(running_offset);

                running_offset += local_indices_for_rank[r].size();

                send_buffer.insert(send_buffer.end(),
                    local_indices_for_rank[r].begin(), local_indices_for_rank[r].end());
            }
        }

        std::vector<uint64_t> selected_local_indices(local_sample_count);

        MPI_Scatterv(send_buffer.data(), send_counts.data(),
            send_displacements.data(), MPI_SIZE_T, selected_local_indices.data(),
            static_cast<int>(local_sample_count), MPI_SIZE_T,
            0, MPI_COMM_WORLD);

        // Temporary host buffers
        std::vector<ParticleOutput> host_particles(local_sample_count);

        std::vector<double> x(local_sample_count), y(local_sample_count), z(local_sample_count);
        std::vector<double> vx(local_sample_count), vy(local_sample_count), vz(local_sample_count);
        std::vector<double> Ex(local_sample_count), Ey(local_sample_count), Ez(local_sample_count);
        std::vector<uint64_t> weight(local_sample_count);

        // Do the copies
        for (size_t j = 0; j < local_sample_count; j++) {
            size_t i = static_cast<size_t>(selected_local_indices[j]);

            GPU_MEMCPY_D2H_ASYNC(&x[j],      electrons.data.x      + i, sizeof(double));
            GPU_MEMCPY_D2H_ASYNC(&y[j],      electrons.data.y      + i, sizeof(double));
            GPU_MEMCPY_D2H_ASYNC(&z[j],      electrons.data.z      + i, sizeof(double));

            GPU_MEMCPY_D2H_ASYNC(&vx[j],     electrons.data.vx     + i, sizeof(double));
            GPU_MEMCPY_D2H_ASYNC(&vy[j],     electrons.data.vy     + i, sizeof(double));
            GPU_MEMCPY_D2H_ASYNC(&vz[j],     electrons.data.vz     + i, sizeof(double));

            GPU_MEMCPY_D2H_ASYNC(&Ex[j],     electrons.data.Ex     + i, sizeof(double));
            GPU_MEMCPY_D2H_ASYNC(&Ey[j],     electrons.data.Ey     + i, sizeof(double));
            GPU_MEMCPY_D2H_ASYNC(&Ez[j],     electrons.data.Ez     + i, sizeof(double));

            GPU_MEMCPY_D2H_ASYNC(&weight[j], electrons.data.weight + i, sizeof(uint64_t));
        }

        GPU_DEVICE_SYNCHRONIZE();

        // Put stuff in the output struct
        for (size_t j = 0; j < local_sample_count; j++) {
            host_particles[j] = {
                x[j], y[j], z[j],
                vx[j], vy[j], vz[j],
                Ex[j], Ey[j], Ez[j],
                weight[j]
            };
        }

        // Get the mpi file offsets, for parallel output
        std::vector<MPI_Offset> sample_displacements(size, 0);

        for (int r = 1; r < size; r++) {
            sample_displacements[r] = sample_displacements[r - 1]
                + static_cast<MPI_Offset>(local_sample_counts[r - 1]);
        }

        MPI_Offset local_offset = sample_displacements[rank] * sizeof(ParticleOutput);

        MPI_Offset header_size = sizeof(double) + sizeof(size_t);

        size_t total_output_particles_size_t =
            static_cast<size_t>(total_output_particles);

        // Now do the write
        MPI_File fh;

        MPI_File_open(MPI_COMM_WORLD, output_file.c_str(),
            MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);

        if (rank == 0) {
            MPI_File_write_at(fh, 0, &simulation_time, 1,
                MPI_DOUBLE, MPI_STATUS_IGNORE);

            MPI_File_write_at(fh, sizeof(double), &total_output_particles_size_t,
                1, MPI_SIZE_T, MPI_STATUS_IGNORE );
        }

        MPI_File_write_at(fh, header_size + local_offset,
            host_particles.data(), local_sample_count * sizeof(ParticleOutput),
            MPI_BYTE, MPI_STATUS_IGNORE);

        MPI_File_close(&fh);

        printf("Rank %d wrote %zu sampled particles to shared file.\n",
               rank, local_sample_count);
    }





    using namespace amrex;

    GPU_HOST void binaryFieldData(const Fabs& mfs, double simulation_time, bool is_master) {
        if (!is_master) return;

        // 1) Average face-centered E to cell centers (3 comps: Ex,Ey,Ez at cell centers)
        MultiFab Ecc(mfs.ba, mfs.dm, 3, 0); // mfs.ba is cell-centered (from potential)
        amrex::average_face_to_cellcenter(Ecc, 0, { &mfs.Ex, &mfs.Ey, &mfs.Ez });

        // 2) Magnitude into a scalar cell-centered MF
        MultiFab Emag(mfs.ba, mfs.dm, 1, 0);
        for (MFIter mfi(Ecc); mfi.isValid(); ++mfi) {
            auto const& ecc = Ecc.const_array(mfi);
            auto const& emg = Emag.array(mfi);
            const Box& bx = mfi.validbox();
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Real ex = ecc(i,j,k,0);
                Real ey = ecc(i,j,k,1);
                Real ez = ecc(i,j,k,2);
                emg(i,j,k,0) = std::sqrt(ex*ex + ey*ey + ez*ez);
            });
        }

        // 3) Write as a cell-centered 3D volume
        const Box dom = mfs.ba.minimalBox();            // cell-centered domain
        const IntVect lo = dom.smallEnd();
        const IntVect hi = dom.bigEnd();
        const int nx = hi[0]-lo[0]+1, ny = hi[1]-lo[1]+1, nz = hi[2]-lo[2]+1;
        const size_t n = static_cast<size_t>(nx)*ny*nz;

        std::vector<double> h(n, 0.0);
        for (MFIter mfi(Emag); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const auto& fab = Emag[mfi];
            for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); k++)
                for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); j++)
                    for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); i++) {
                        size_t idx = (size_t)(k-lo[2])*ny*nx + (j-lo[1])*nx + (i-lo[0]);
                        h[idx] = fab(IntVect(i,j,k),0);
                    }
        }

        std::ostringstream fn; fn.setf(std::ios::scientific);
        fn << "../output/binary/field/field_" << std::setprecision(3)
        << simulation_time << ".bin";
        std::ofstream ofs(fn.str(), std::ios::binary);
        if (!ofs) amrex::Abort("Cannot open field file");
        ofs.write(reinterpret_cast<const char*>(&simulation_time), sizeof(double));
        ofs.write(reinterpret_cast<const char*>(&nx), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(&ny), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(&nz), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(h.data()), n*sizeof(double));
    }




    GPU_HOST void binaryDensityData(const Fabs& mfs, double simulation_time, 
        bool is_master) {
        

        if (!is_master) return;  // Only master rank writes

        const Box& domain = mfs.electron_grid.boxArray().minimalBox();
        const IntVect dom_lo = domain.smallEnd();
        const IntVect dom_hi = domain.bigEnd();

        const int nx = dom_hi[0] - dom_lo[0] + 1;
        const int ny = dom_hi[1] - dom_lo[1] + 1;
        const int nz = dom_hi[2] - dom_lo[2] + 1;
        const size_t total_cells = static_cast<size_t>(nx) * ny * nz;

        std::vector<double> electron_data(total_cells, 0.0);
        std::vector<double> pos_data(total_cells, 0.0);
        std::vector<double> neg_data(total_cells, 0.0);

        // Fill data in z-major order
        for (MFIter mfi(mfs.electron_grid); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const auto& fab_elec = mfs.electron_grid[mfi];
            const auto& fab_pos = mfs.pos_ion_grid[mfi];
            const auto& fab_neg = mfs.neg_ion_grid[mfi];


            for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); k++) {
                for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); j++) {
                    for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); i++) {
                        size_t index = (static_cast<size_t>(k - dom_lo[2]) * ny + (j - dom_lo[1])) * nx + (i - dom_lo[0]);
                        electron_data[index] = fab_elec(IntVect(i, j, k), 0);
                        pos_data[index] = fab_pos(IntVect(i,j,k), 0);
                        neg_data[index] = fab_neg(IntVect(i,j,k), 0);
                    }
                }
            }
        }

        // Create filename
        std::ostringstream filename_stream;
        filename_stream << "../output/binary/density/density_electron_"
                        << std::scientific << std::setprecision(3)
                        << simulation_time << ".bin";
        std::string output_file = filename_stream.str();

        // Write to binary file
        std::ofstream ofs_elec(output_file, std::ios::binary);
        if (!ofs_elec) {
            amrex::Abort("Failed to open output file for amrex density data.");
        }

        // Write header: simulation time and grid dimensions
        ofs_elec.write(reinterpret_cast<const char*>(&simulation_time), sizeof(double));
        ofs_elec.write(reinterpret_cast<const char*>(&nx), sizeof(int));
        ofs_elec.write(reinterpret_cast<const char*>(&ny), sizeof(int));
        ofs_elec.write(reinterpret_cast<const char*>(&nz), sizeof(int));

        // Write electron data
        ofs_elec.write(reinterpret_cast<const char*>(electron_data.data()), total_cells * sizeof(double));
        ofs_elec.close();


        // Now for positive ion data
        std::ostringstream filename_pos;
        filename_pos << "../output/binary/density/density_pos_"
                        << std::scientific << std::setprecision(3)
                        << simulation_time << ".bin";
        output_file = filename_pos.str();

      // Write to binary file
        std::ofstream ofs_pos(output_file, std::ios::binary);
        if (!ofs_pos) {
            amrex::Abort("Failed to open output file for amrex density data.");
        }

        // Write header: simulation time and grid dimensions
        ofs_pos.write(reinterpret_cast<const char*>(&simulation_time), sizeof(double));
        ofs_pos.write(reinterpret_cast<const char*>(&nx), sizeof(int));
        ofs_pos.write(reinterpret_cast<const char*>(&ny), sizeof(int));
        ofs_pos.write(reinterpret_cast<const char*>(&nz), sizeof(int));

        // Write electron data
        ofs_pos.write(reinterpret_cast<const char*>(pos_data.data()), total_cells * sizeof(double));
        ofs_pos.close();





        // Now for negative ion data
        std::ostringstream filename_neg;
        filename_neg << "../output/binary/density/density_neg_"
                        << std::scientific << std::setprecision(3)
                        << simulation_time << ".bin";
        output_file = filename_neg.str();

      // Write to binary file
        std::ofstream ofs_neg(output_file, std::ios::binary);
        if (!ofs_neg) {
            amrex::Abort("Failed to open output file for amrex density data.");
        }

        // Write header: simulation time and grid dimensions
        ofs_neg.write(reinterpret_cast<const char*>(&simulation_time), sizeof(double));
        ofs_neg.write(reinterpret_cast<const char*>(&nx), sizeof(int));
        ofs_neg.write(reinterpret_cast<const char*>(&ny), sizeof(int));
        ofs_neg.write(reinterpret_cast<const char*>(&nz), sizeof(int));

        // Write electron data
        ofs_neg.write(reinterpret_cast<const char*>(neg_data.data()), total_cells * sizeof(double));
        ofs_neg.close();

       // std::cout << "Master rank wrote amrex density data to " << output_file << " with " << total_cells << " values.\n";
    }

    GPU_HOST void binaryData(double t, ElectronSystem electrons, Fabs& mfs, bool is_master) {
        
        WriteOut::binaryParticleData(electrons, t, 10000);

        // Grid data is never computed in swarm experiments
        if constexpr (!InitConditions::swarm) {
            WriteOut::binaryFieldData(mfs, t, is_master);
            WriteOut::binaryDensityData(mfs, t, is_master);
        }

        
    }








} // namespace WriteOut
