#include <iostream>
#include <omp.h>
#include <mpi.h>
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Gpu.H>
#include "include/backend.hpp"
#include "include/resample/reweight.hpp"
#include "include/basic.hpp"
#include "include/partition.hpp"
#include "include/init_conditions.hpp"
#include "include/electron.hpp"
#include "include/ion.hpp"
#include "include/particle_system.hpp"
#include "include/cs_utils.hpp"
#include "include/cs_container.hpp"
#include "include/output.hpp"
#include "include/bench_config.hpp"
#include "include/rebalance.hpp"
#include "include/poisson/solver.hpp"
#include "include/runtime.hpp"

using namespace amrex;

int main(int argc, char* argv[]) {    

    RuntimeOptions options = parse_runtime_options(argc, argv);

    bool leader = options.leader;
    bool resample = options.resample;
    bool chatty = options.chatty;

    std::cout << "Runtime options:\n";
    std::cout << "  leader     = " << leader << "\n";
    std::cout << "  resample   = " << resample << "\n";
    std::cout << "  chatty     = " << chatty << "\n";
    std::cout << "  output_interval = " << options.output_interval << "\n";
    std::cout << "  atmosphere = " << options.atmosphere_file << "\n";
    std::cout << "  swarm      = " << InitConditions::swarm << "\n";


    // For swarm data output
    ofstream outfile("../output/particle_data.txt");
    if (!outfile.is_open()) cerr << "Error opening particle data file " << std::endl;
    outfile << "t       N       <e>       <x>       <y>       <z>       <x2>       <y2>       <z2>       <vx>       <vy>       <vz>       <xvx>      <yvy>      <zvz>      attached       generated       Nw       ionised_w       photoionised_w       attached_w" << std::endl;

    // For timings
    double t1 = 0;
    double t2 = 0;
    double avg_t = 0;

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
            
    int master = 0;
    bool is_master = (rank == master);

    // -------
    // Be careful with these values!!
    // We use a binding script that enforces ROCR_VISIBLE_DEVICES.
    // So these values are not accurate when read out.
    // We just use them to get device properties!
    int device_count;
    GPU_GET_DEVICE_COUNT(device_count);

    int devID = rank % device_count;
    GPU_SET_DEVICE(devID);
    // -------

    // Set amrex memory partition
    bool build_parm_parse_from_command_line = false;
    long long the_arena_init_size = partitions::get_amrex_mem(is_master);
    {
        ParmParse pp("amrex");
        pp.add("the_arena_init_size", the_arena_init_size);
    }
    partitions::calculate_max_particles(size, is_master, true);

    // Set up swarm code benchmarking, if wanted
    loadConfig("../config_bench.txt");
    if (is_master) printBenchmarkConfig();

    // Read electron cross-section data from file
    CSContainer* cs = CSUtils::readCS(is_master, options.atmosphere_file);

    // Calculate first t_p to pass as initialiser
    double poisson_time = getPoissonStep(en2velocity(InitConditions::initial_energy));
    
    // Allocate and initialise particles
    ParticleSystem system = ParticleSystem(cs, rank, poisson_time);

    GPU_DEVICE_SYNCHRONIZE();

    // Alloc and initialise counters (for data output)
    CollisionCounters* counters = static_cast<CollisionCounters*>(GPU_MALLOC_MANAGED(sizeof(CollisionCounters)));
    counters->generated = 0;
    counters->attached = 0;
    counters->ionised_w = 0;
    counters->photoionised_w = 0;
    counters->attached_w = 0;

    Initialize(argc, argv, build_parm_parse_from_command_line, MPI_COMM_WORLD);
    {   // amrex init

        Arena::PrintUsage();

        int ncomp = 1;  // no. components in multifab
        int nghost = 1; // no. ghost cells

        // Create MultiFabs for AMReX
        Fabs mfs_owner(1, 1, false);  // lives on rank 0
        Fabs mfs_local(1, 1, true);   // lives on this rank

        double current_time = 0.0;
        int iter = 0;   // counter
        int output_interval = options.output_interval;  // how often to do binary output (set in [runtime] of the toml)
        // note: swarm data outputs every iter regardless 

        t1 = omp_get_wtime();
        while (current_time < InitConditions::end_time) {
           
            // One t_p of colisions
            system.update(counters, poisson_time, mfs_local);

            MPI_Barrier(MPI_COMM_WORLD);

            current_time += poisson_time;
            iter++;

            // Shuffle the dead particles before output
            Reweight::moveDead(system.electrons.data, system.electrons.n, *system.electrons.max);
            size_t global_n = globalCount(system.electrons.n);

           MPI_Barrier(MPI_COMM_WORLD);

            // This function is calculating v mean ANYWAY
            // Just get it to return it
            double v_mean = WriteOut::swarmData(system.electrons.data, 
                *system.electrons.n, global_n, master, outfile, current_time, 
                counters, poisson_time);

            MPI_Barrier(MPI_COMM_WORLD);
            
            // Calculate next t_p from v_mean
            poisson_time = getPoissonStep(v_mean);

            MPI_Barrier(MPI_COMM_WORLD);
            
            // Space charge effects (deposit, solve, distribute field)
            // Not in swarm experiments: background field only
            if constexpr (!InitConditions::swarm) {
                Poisson::spaceCharges(mfs_owner, mfs_local, system.electrons.data,
                    *system.electrons.n, system.ions.data, *system.ions.n, master, leader);
            }
            
            MPI_Barrier(MPI_COMM_WORLD);
            
            // Binary outputs
            if (iter == 1 || iter % output_interval == 0) {
                WriteOut::binaryData(current_time, system.electrons, mfs_owner, is_master);
            }

            MPI_Barrier(MPI_COMM_WORLD);

            // Resample
            if (resample) Reweight::driver(system.electrons.data, system.electrons.n, 
              *system.electrons.max, global_n, master);

            MPI_Barrier(MPI_COMM_WORLD);

            // Shuffle particles among ranks
            // Must be called after resample!
            rebalance(*system.electrons.n, system.electrons.data, 
                *system.electrons.max);

            MPI_Barrier(MPI_COMM_WORLD);
            
        }   // end while t < t_end

        t2 = omp_get_wtime();

        // Write out for the last data step
        WriteOut::binaryData(current_time, system.electrons, mfs_owner, is_master);

    }   // end amrex region
    Finalize();

    if (chatty) WriteOut::logPerformance(t1, t2, *system.electrons.n, master);
    
    MPI_Finalize();



    return 0;


}   // end main