#pragma once
#include <mpi.h>
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_BCUtil.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_BaseFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Gpu.H>
#include <cstring>
#include "fabs.hpp"
#include "field.hpp"

using namespace std; 

// We gather charges and scatter fields.

namespace Distribute {

    // Creates a serial distributionmapping where 
    // all boxes exist only on the master
    AMREX_GPU_HOST 
    DistributionMapping makeSerialDM(BoxArray ba, int master) {
        
        Vector<int> proc_map(ba.size(), master); // all boxes to rank 0
        DistributionMapping dm(proc_map);

        return dm;
    }

    // The parallel distributionmapping where each rank 
    // owns one Fabs object
    AMREX_GPU_HOST 
    DistributionMapping makeParallelDM(BoxArray ba, int rank){

        Vector<int> proc_map(ba.size(), rank);  // assign all boxes to this rank
        return DistributionMapping(proc_map);


    }

    namespace Gather {

        // amrex's straightforward implementation of the reduction
        // reduces multifabs on all ranks 
        AMREX_GPU_HOST 
        void amrReduction(MultiFab& mf, int master) {
            for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
                auto& fab = mf[mfi];
                ParallelReduce::Sum(fab.dataPtr(), int(fab.size()), 0, ParallelDescriptor::Communicator()); 
            }
        }

        // hierarchical reduction implementation with device pointers
        // requires HIP-aware MPI!
        // may be very fiddly to debug
        AMREX_GPU_HOST 
        void deviceMem(MultiFab& mf, int master) {
            const int world_rank = ParallelDescriptor::MyProc();
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mf.size() == 1, "Expected only one FArrayBox per MultiFab");

            auto& fab = mf[0];
            Real* device_data = fab.dataPtr();  // Device pointer (HIP memory)
            const int count = fab.size();

            // Step 1: Create intra-node communicator
            MPI_Comm node_comm;
            MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);

            int node_rank, node_size;
            MPI_Comm_rank(node_comm, &node_rank);
            MPI_Comm_size(node_comm, &node_size);

            // Step 2: Create inter-node communicator (only node leaders participate)
            MPI_Comm leader_comm;
            int color = (node_rank == 0) ? 0 : MPI_UNDEFINED;
            MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &leader_comm);

            // Step 3: Intra-node reduction directly on device memory
            if (node_rank == 0) {
                MPI_Reduce(MPI_IN_PLACE, device_data, count, MPI_DOUBLE, MPI_SUM, 0, node_comm);
            } else {
                MPI_Reduce(device_data, nullptr, count, MPI_DOUBLE, MPI_SUM, 0, node_comm);
            }

            // Step 4: Inter-node reduction directly on device memory
            if (node_rank == 0) {
                if (world_rank == master) {
                    MPI_Reduce(MPI_IN_PLACE, device_data, count, MPI_DOUBLE, MPI_SUM, master, leader_comm);
                } else {
                    MPI_Reduce(device_data, nullptr, count, MPI_DOUBLE, MPI_SUM, master, leader_comm);
                }
            }

            MPI_Comm_free(&node_comm);
            if (node_rank == 0) {
                MPI_Comm_free(&leader_comm);
            }
        }

        // hierarchical reduction implementation using pinned memory
        AMREX_GPU_HOST 
        void pinnedMem(MultiFab& mf, int master) {
            const int world_rank = ParallelDescriptor::MyProc();
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mf.size() == 1, "Expected only one FArrayBox per MultiFab");

            auto& fab = mf[0];
            Real* device_data = fab.dataPtr();  // Device pointer
            const int count = fab.size();

            // Step 1: Create intra-node communicator
            MPI_Comm node_comm;
            MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);

            int node_rank, node_size;
            MPI_Comm_rank(node_comm, &node_rank);
            MPI_Comm_size(node_comm, &node_size);

            // Step 2: Create inter-node communicator (only node leaders participate)
            MPI_Comm leader_comm;
            int color = (node_rank == 0) ? 0 : MPI_UNDEFINED;
            MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &leader_comm);

            // Step 3: Copy device data to pinned host memory
            Gpu::PinnedVector<Real> host_data(count);
            Gpu::copy(Gpu::deviceToHost, device_data, device_data + count, host_data.begin());

            // Step 4: Intra-node reduction to node leader
            Gpu::PinnedVector<Real> node_result;
            if (node_rank == 0) {
                node_result.resize(count);
            }

            MPI_Reduce(host_data.data(), node_rank == 0 ? node_result.data() : nullptr,
                    count, MPI_DOUBLE, MPI_SUM, 0, node_comm);

            // Step 5: Inter-node reduction to global master
            Gpu::PinnedVector<Real> global_result;
            if (node_rank == 0) {
                if (world_rank == master) {
                    global_result.resize(count);
                }

                MPI_Reduce(node_result.data(), world_rank == master ? global_result.data() : nullptr,
                        count, MPI_DOUBLE, MPI_SUM, master, leader_comm);
            }

            // Step 6: Copy result back to device
            if (world_rank == master) {
                Gpu::copy(Gpu::hostToDevice, global_result.begin(), global_result.end(), device_data);
            }

            MPI_Comm_free(&node_comm);
            if (node_rank == 0) {
                MPI_Comm_free(&leader_comm);
            }
        }



        // Simple hierarchical deduction with host memory 
        // most default implementation
        AMREX_GPU_HOST 
        void hostMem(MultiFab& mf, int master) {
            const int world_rank = amrex::ParallelDescriptor::MyProc();
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mf.size() == 1, "Expected only one FArrayBox per MultiFab");

            auto& fab = mf[0];
            Real* data = fab.dataPtr();
            const int count = fab.size();

            // Step 1: Create intra-node communicator
            MPI_Comm node_comm;
            MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);

            int node_rank, node_size;
            MPI_Comm_rank(node_comm, &node_rank);
            MPI_Comm_size(node_comm, &node_size);

            // Step 2: Create inter-node communicator (only node leaders participate)
            MPI_Comm leader_comm;
            int color = (node_rank == 0) ? 0 : MPI_UNDEFINED;
            MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &leader_comm);

            // Step 3: Intra-node reduction to node leader
            Real* node_result = (node_rank == 0) ? new Real[count] : nullptr;
            MPI_Reduce(data, node_result, count, MPI_DOUBLE, MPI_SUM, 0, node_comm);

            // Step 4: Inter-node reduction to global master
            if (node_rank == 0) {
                Real* global_result = (world_rank == master) ? new Real[count] : nullptr;
                MPI_Reduce(node_result, global_result, count, MPI_DOUBLE, MPI_SUM, master, leader_comm);

                if (world_rank == master) {
                    std::memcpy(data, global_result, sizeof(Real) * count);
                    delete[] global_result;
                }

                delete[] node_result;
            }

            MPI_Comm_free(&node_comm);
            if (node_rank == 0) {
                MPI_Comm_free(&leader_comm);
            }
        }

        enum class ReduceBackend { Device, Pinned, Host, Amrex };

        AMREX_FORCE_INLINE AMREX_GPU_HOST 
        void reduction(MultiFab& mf, int master, ReduceBackend be) {
            switch (be)
            {
                case ReduceBackend::Device: deviceMem(mf, master); break;
                case ReduceBackend::Pinned: pinnedMem(mf, master); break;
                case ReduceBackend::Host: hostMem(mf, master); break;
                case ReduceBackend::Amrex: amrReduction(mf, master); break;
            }
        }

        // Gather electron/pos/neg charge into mfs_owner on master rank 
        AMREX_GPU_HOST 
        void gatherCharge(const Fabs& mfs_local, Fabs& mfs_owner, int master,
                                            ReduceBackend backend = ReduceBackend::Pinned){
            AMREX_ALWAYS_ASSERT(mfs_local.ba == mfs_owner.ba);      // same domain boxes
            AMREX_ALWAYS_ASSERT(mfs_local.geom.Domain() == mfs_owner.geom.Domain());
            // We read only valid region; nghost may differ but box arrays must match.

            const int ncomp = 1;
            auto arena = MFInfo().SetArena(The_Device_Arena());

            // ------------- Electrons -------------
            MultiFab tmp_e(mfs_local.ba, mfs_local.dm, ncomp, 0, arena);

            tmp_e.setVal(0.0);

            // Copy valid region (no ghosts) from local deposition into tmp (one FAB per rank)
            MultiFab::Copy(tmp_e, mfs_local.electron_grid, 0, 0, ncomp, 0);

            // Reduce in place onto 'master' rank within tmp_e
            reduction(tmp_e, master, backend);

            // On master, copy reduced valid region into owner's electron_grid
            if (ParallelDescriptor::MyProc() == master) {
                MultiFab::Copy(mfs_owner.electron_grid, tmp_e, 0, 0, ncomp, 0);
                        
            }

            // ------------- Positive ions -------------
            MultiFab tmp_p(mfs_local.ba, mfs_local.dm, ncomp, 0, arena);

            tmp_p.setVal(0.0);
            MultiFab::Copy(tmp_p, mfs_local.pos_ion_grid, 0, 0, ncomp, 0);
            reduction(tmp_p, master, backend);
            if (ParallelDescriptor::MyProc() == master) {
                MultiFab::Copy(mfs_owner.pos_ion_grid, tmp_p, 0, 0, ncomp, 0);
                
            }

            // ------------- Negative ions -------------
            MultiFab tmp_n(mfs_local.ba, mfs_local.dm, ncomp, 0, arena);
            tmp_n.setVal(0.0);
            MultiFab::Copy(tmp_n, mfs_local.neg_ion_grid, 0, 0, ncomp, 0);
            reduction(tmp_n, master, backend);
            if (ParallelDescriptor::MyProc() == master) {
                MultiFab::Copy(mfs_owner.neg_ion_grid, tmp_n, 0, 0, ncomp, 0);
                
            }

            ParallelDescriptor::Barrier(); // safety: ensure gather finished before solve
        }

    }  // namespace Gather

    namespace Scatter {

        // Returns (#reals) in a FAB (includes ghost cells) * ncomp.
        AMREX_FORCE_INLINE AMREX_GPU_HOST
        long nreals_in_fab (const amrex::FArrayBox& fab) {
            return static_cast<long>(fab.box().numPts()) * fab.nComp();
        }

        // Host-staged broadcast: Always works (no GPU-aware MPI needed)
        AMREX_FORCE_INLINE AMREX_GPU_HOST
        void bcast_fab_host_staged (const amrex::FArrayBox* src_on_master,
                                        amrex::FArrayBox& dst_on_all,
                                        int master) {
            using namespace amrex;
            const int myproc = ParallelDescriptor::MyProc();
            const bool am_master = (myproc == master);

            const FArrayBox& ref_fab = am_master ? *src_on_master : dst_on_all;
            const long nreals = nreals_in_fab(ref_fab);

            // Pinned staging buffer for better host<->device copy & MPI
            Gpu::PinnedVector<Real> hbuf(nreals);

            #ifdef AMREX_USE_GPU
                if (am_master) {
                    // device -> host
                    Gpu::copy(Gpu::deviceToHost, src_on_master->dataPtr(),
                            src_on_master->dataPtr() + nreals, hbuf.data());
                    Gpu::streamSynchronize();
                }
            #else
                if (am_master) {
                    std::memcpy(hbuf.data(), src_on_master->dataPtr(), nreals*sizeof(Real));
                }
            #endif
                // MPI broadcast on host buffer
                ParallelDescriptor::Bcast(hbuf.data(), nreals, master);

            #ifdef AMREX_USE_GPU
                // host -> device
                Gpu::copy(Gpu::hostToDevice, hbuf.data(), hbuf.data()+nreals, dst_on_all.dataPtr());
                Gpu::streamSynchronize();
            #else
                std::memcpy(dst_on_all.dataPtr(), hbuf.data(), nreals*sizeof(Real));
            #endif
        }

        // (Optional) GPU-aware MPI path: Only use if MPI supports device ptrs
        AMREX_FORCE_INLINE AMREX_GPU_HOST
        void bcast_fab_device_aware (const amrex::FArrayBox* src_on_master,
                                            amrex::FArrayBox& dst_on_all,
                                            int master) {
            using namespace amrex;
            const int myproc = ParallelDescriptor::MyProc();
            const bool am_master = (myproc == master);

            const FArrayBox& ref_fab = am_master ? *src_on_master : dst_on_all;
            const long nreals = nreals_in_fab(ref_fab);

            if (am_master) {
                ParallelDescriptor::Bcast(const_cast<Real*>(src_on_master->dataPtr()),
                                        nreals, master);
                // Optionally also copy into dst_on_all if different buffer than src
                if (&dst_on_all != src_on_master) {
                    Gpu::copy(Gpu::deviceToDevice,
                            src_on_master->dataPtr(),
                            src_on_master->dataPtr()+nreals,
                            dst_on_all.dataPtr());
                    Gpu::streamSynchronize();
                }
            } else {
                ParallelDescriptor::Bcast(dst_on_all.dataPtr(), nreals, master);
            }
        }



        // Broadcast one MultiFab (assumes BA.size() == 1 and same BA/ncomp/ngrow)
        AMREX_FORCE_INLINE AMREX_GPU_HOST
        void BcastOneMF (amrex::MultiFab& src_on_master,
                                amrex::MultiFab& dst_on_all,
                                int master,
                                bool use_gpu_aware_mpi = false) {

            // Does some safety checks
            AMREX_ALWAYS_ASSERT(src_on_master.size() == 1);
            AMREX_ALWAYS_ASSERT(dst_on_all.size() == 1);
            AMREX_ALWAYS_ASSERT(src_on_master.nComp() == dst_on_all.nComp());
            AMREX_ALWAYS_ASSERT(src_on_master.nGrowVect() == dst_on_all.nGrowVect());
            AMREX_ALWAYS_ASSERT(src_on_master.boxArray()[0] == dst_on_all.boxArray()[0]);

            const bool am_master = (ParallelDescriptor::MyProc() == master);

            const FArrayBox* sfab = am_master ? &src_on_master[0] : nullptr;
            FArrayBox& dfab = dst_on_all[0];

            if (use_gpu_aware_mpi) {
                bcast_fab_device_aware(sfab, dfab, master);
            } else {
                bcast_fab_host_staged(sfab, dfab, master);
            }
        }

        // Broadcast all fields
        AMREX_FORCE_INLINE AMREX_GPU_HOST
        void broadcastSimple (Fabs& mfs_owner, Fabs& mfs_local, int master,
                                    bool use_gpu_aware_mpi = false) {
            BcastOneMF(mfs_owner.Ex, mfs_local.Ex, master, use_gpu_aware_mpi);
            BcastOneMF(mfs_owner.Ey, mfs_local.Ey, master, use_gpu_aware_mpi);
            BcastOneMF(mfs_owner.Ez, mfs_local.Ez, master, use_gpu_aware_mpi);

        }


        // Broadcasts the contents of a MultiFab from the master rank to all other ranks.
        // Assumes that all ranks have identically structured MultiFabs (same BoxArray and DistributionMapping).
        // Each rank ends up with a full copy of the field data.
        // Alternative approach to above function, use whichever works best
        // Parameters:
        // - mf: The MultiFab to broadcast (each rank must have the same structure).
        // - master: The rank that holds the valid data and will broadcast it.
        AMREX_GPU_HOST
        void broadcastField(MultiFab& mf, int master) {
            // Get the current MPI rank
            const int rank = ParallelDescriptor::MyProc();

            // Number of components per cell (e.g., 1 for scalar fields)
            const int ncomp = mf.nComp();

            // Loop over all valid FArrayBoxes in the MultiFab
            for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
                // Get a reference to the current FArrayBox
                FArrayBox& fab = mf[mfi];

                // Get the valid region of the box (excluding ghost cells)
                const Box& bx = mfi.validbox();

                // Compute the total number of values to broadcast: number of points × components
                size_t npts = bx.numPts() * ncomp;

                // Get a pointer to the raw data in the FArrayBox
                Real* data = fab.dataPtr();

                // Broadcast the data from the master rank to all other ranks
                // NOTE: This assumes Real == double. If using single precision, change MPI_DOUBLE to MPI_FLOAT.
                MPI_Bcast(data, npts, MPI_DOUBLE, master, MPI_COMM_WORLD);
            }
        }

        // Copies master-only field into distributed field and then broadcasts it
        AMREX_GPU_HOST
        void redistributeField(Fabs& mfs, int master, BoxArray ba, DistributionMapping parallel_dm) {

            const int rank = amrex::ParallelDescriptor::MyProc();
            bool is_master = (rank == master);

            MultiFab Ex_serial = std::move(mfs.Ex);
            MultiFab Ey_serial = std::move(mfs.Ey);
            MultiFab Ez_serial = std::move(mfs.Ez);

            BoxArray x_ba = amrex::convert(ba, IntVect(1,0,0));
            BoxArray y_ba = amrex::convert(ba, IntVect(0,1,0));
            BoxArray z_ba = amrex::convert(ba, IntVect(0,0,1));

            mfs.Ex = MultiFab(x_ba, parallel_dm, mfs.ncomp, mfs.nghost);
            mfs.Ey = MultiFab(y_ba, parallel_dm, mfs.ncomp, mfs.nghost);
            mfs.Ez = MultiFab(z_ba, parallel_dm, mfs.ncomp, mfs.nghost);

            if (is_master) {
                mfs.Ex.ParallelCopy(Ex_serial, 0, 0, mfs.ncomp);
                mfs.Ey.ParallelCopy(Ey_serial, 0, 0, mfs.ncomp);
                mfs.Ez.ParallelCopy(Ez_serial, 0, 0, mfs.ncomp);
            }

            broadcastField(mfs.Ex, master);
            broadcastField(mfs.Ey, master);
            broadcastField(mfs.Ez, master);
        }

        // Prints out the exact central cell value of given multifab
        AMREX_FORCE_INLINE AMREX_GPU_HOST
        void debugPrint(const MultiFab& mf) {

            const int rank = amrex::ParallelDescriptor::MyProc();
            Box domain = mf.boxArray().minimalBox();
            IntVect centre = (domain.smallEnd() + domain.bigEnd()) / 2;

            for(MFIter mfi(mf); mfi.isValid(); ++mfi ){
                
                const Box& bx = mfi.growntilebox(1);
                auto const& fab = mf.array(mfi);
                
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    if (i == centre[0] && j == centre[1] && k == centre[2]) {
                        printf("Rank %d got a centre value of %g \n", rank, fab(i,j,k));
                    }
                    
                });

            }

        }

    }   // namespace scatter

}
