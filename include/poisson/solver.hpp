#pragma once
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_BCRec.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_MLPoisson.H>
#include <AMReX_MLMG.H>
#include <AMReX_IntVect.H>
#include <AMReX_MLLinOp.H>
#include <AMReX_BCUtil.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_Gpu.H>
#include <AMReX_REAL.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelContext.H>
#include <AMReX.H>
#include <mpi.h>
#include <omp.h>
#include "../init_conditions.hpp"
#include "../constants.hpp"
#include "../device_helpers.hpp"
#include "fabs.hpp"
#include "deposit.hpp"
#include "field.hpp"
#include "distribute.hpp"
#include "leader.hpp"



using namespace amrex;

namespace Poisson {

    // Debugger printing function
    AMREX_GPU_HOST 
    void printValueAt(const amrex::MultiFab& mf, int i, int j, int k, int comp = 0) {
        for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
            const amrex::Box& box = mfi.validbox();
            if (box.contains(amrex::IntVect(AMREX_D_DECL(i, j, k)))) {
                const auto& fab = mf[mfi];
                const auto arr = fab.array();  // Get Array4<Real> view

                // Allocate device and host memory
                amrex::Gpu::DeviceVector<amrex::Real> d_val(1);
                amrex::Real* d_ptr = d_val.data();

                // Launch GPU kernel
                amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE (int) {
                    d_ptr[0] = arr(i,j,k,comp);
                });

                // Copy back to host
                amrex::Real h_val;
                amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_ptr, d_ptr + 1, &h_val);
                amrex::Gpu::streamSynchronize();

                std::cout << "Value at (" << i << "," << j << "," << k << ") = " << h_val << std::endl;
                return;
            }
        }

        std::cout << "Coordinate not found in any box!" << std::endl;
    }

    // Debugger to check charge neutrality
    AMREX_GPU_HOST 
    void checkChargeNeutrality(Fabs& mfs, int rank) {
        const auto g = mfs.geom.data();
        const Real* d = g.CellSize();
        const Real vol = d[0]*d[1]*d[2];

        Real pos_local = mfs.pos_ion_grid.sum(0, true);
        Real neg_local = (mfs.electron_grid.sum(0, true) + mfs.neg_ion_grid.sum(0, true));

        double pos_sum = 0, neg_sum = 0;
        MPI_Reduce(&pos_local, &pos_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&neg_local, &neg_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            const double diff = pos_sum - neg_sum;    // [m^-3], sum of densities
            const double Npos = pos_sum * vol;        // total particles (number)
            const double Nneg = neg_sum * vol;
            const double dN   = diff * vol;
            double rel_error = dN / std::max(1.0, (Npos+Nneg)*0.5);

            int tol_abs = 1;  // a single particle
            double tol_rel = 1e-10;  // a small number

            bool neutral = false; 

            if (dN < tol_abs && rel_error < tol_rel) neutral = true;

            if (neutral) printf("Grids are charge neutral!\n");
            else {
                printf("Charge neutrality violated! \n");
                printf("Σn_pos = %.6e m^-3, Σn_neg = %.6e m^-3, ΔΣn = %.6e m^-3\n",
                    pos_sum, neg_sum, diff);
                printf("N_pos  = %.6e,      N_neg  = %.6e,      ΔN  = %.6e (%.3g %%)\n",
                    Npos, Nneg, dN, 100.0 * rel_error);
            }
        }
    }

    void solverSubComm(Fabs& mfs, int master) {
        // Build a sub-communicator containing only the master
        MPI_Comm world = amrex::ParallelDescriptor::Communicator();
        MPI_Comm sub   = MPI_COMM_NULL;

        int const myproc = amrex::ParallelDescriptor::MyProc();
        int const color  = (myproc == master) ? 1 : MPI_UNDEFINED;
        MPI_Comm_split(world, color, myproc, &sub);

        if (myproc == master) {
            // Only master pushes the sub-communicator
            amrex::ParallelContext::push(sub);

            // ---- everything below runs ONLY on the master ----
            auto devinfo = amrex::MFInfo().SetArena(amrex::The_Device_Arena());

            BoxArray const& grids = mfs.electron_grid.boxArray();
            DistributionMapping const& dmap = mfs.electron_grid.DistributionMap();

            MultiFab phi(grids, dmap, 1, 1, devinfo);
            phi.setVal(0.0);

            MultiFab rhs(grids, dmap, 1, 0, devinfo);

            // Dirichlet ghost planes (your code; consider the robust variant I suggested)
            const Box dom = mfs.geom.Domain();
            const int klo = dom.smallEnd(2), khi = dom.bigEnd(2);

            Real ambient_field = static_cast<Real>(InitConditions::background_field_z);
            Real Lz = mfs.geom.ProbHi(2) - mfs.geom.ProbLo(2);
            Real phi_bottom = Real(0.0);
            Real phi_top    = -ambient_field * Lz;

            for (MFIter mfi(phi, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& vbx = mfi.validbox();
                auto const& arr = phi.array(mfi);
                if (vbx.smallEnd(2) == klo) {
                    const Box gbx_lo = amrex::adjCellLo(vbx, 2, 1);
                    amrex::ParallelFor(gbx_lo, [=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                        arr(i,j,k) = phi_bottom;
                    });
                }
                if (vbx.bigEnd(2) == khi) {
                    const Box gbx_hi = amrex::adjCellHi(vbx, 2, 1);
                    amrex::ParallelFor(gbx_hi, [=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                        arr(i,j,k) = phi_top;
                    });
                }
            }

            Gpu::synchronize();

            amrex::LPInfo info;
            info.setAgglomeration(true);
            info.setConsolidation(false);
            info.setMaxCoarseningLevel(0);  

            auto healthy_depth = [](IntVect len)->int {
                int d=0; IntVect cur=len;
                while ((cur[0]%2==0)&&(cur[1]%2==0)&&(cur[2]%2==0) &&
                    cur[0] >= 8 && cur[1] >= 8 && cur[2] >= 8) {
                    ++d; cur[0]/=2; cur[1]/=2; cur[2]/=2;
                }
                return d;
            };
            int depth = healthy_depth(mfs.geom.Domain().length());
            info.setMaxCoarseningLevel(std::min(depth, 3)); // 2–3 usually gives big wins

            amrex::MLPoisson lop({mfs.geom}, {grids}, {dmap}, info);
            lop.setDomainBC(
                {AMREX_D_DECL(amrex::LinOpBCType::Neumann,
                            amrex::LinOpBCType::Neumann,
                            amrex::LinOpBCType::Dirichlet)},
                {AMREX_D_DECL(amrex::LinOpBCType::Neumann,
                            amrex::LinOpBCType::Neumann,
                            amrex::LinOpBCType::Dirichlet)}
            );
            lop.setLevelBC(0, &phi);

            amrex::MLMG mlmg(lop);
            mlmg.setVerbose(1);

            mlmg.setMaxFmgIter(1);      // one FMG cycle before V-cycles
            mlmg.setMaxIter(100);    

            // rhs: (pos - neg - elec) * (q/eps0)
            MultiFab::Copy(rhs, mfs.pos_ion_grid, 0, 0, 1, 0);
            MultiFab::Subtract(rhs, mfs.neg_ion_grid, 0, 0, 1, 0);
            MultiFab::Subtract(rhs, mfs.electron_grid, 0, 0, 1, 0);

            Real unit_charge = static_cast<Real>(constants::electron_charge);
            Real eps0        = static_cast<Real>(constants::epsilon0);
            rhs.mult(unit_charge / eps0, 0);

            mlmg.solve({&phi}, {&rhs}, 1e-12, 0.0);

            Gpu::synchronize();

            // E = -grad(phi)
            mfs.Ex.setVal(0.0); mfs.Ey.setVal(0.0); mfs.Ez.setVal(0.0);
            amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> grads(1);
            grads[0] = { &mfs.Ex, &mfs.Ey, &mfs.Ez };
            mlmg.getGradSolution(grads, amrex::LinOpEnumType::Location::FaceCenter);
            mfs.Ex.mult(-1.0); mfs.Ey.mult(-1.0); mfs.Ez.mult(-1.0);

            amrex::ParallelContext::pop();
            MPI_Comm_free(&sub);  // free the single-rank sub-communicator

        }

        // For safety
        amrex::ParallelDescriptor::Barrier();

    }

    
    AMREX_GPU_HOST 
    void solver(Fabs& mfs, bool is_master) {

        Real ambient_field = static_cast<Real>(InitConditions::background_field_z);
        Real permittivity = static_cast<Real>(constants::epsilon0); 
        Real unit_charge = static_cast<Real>(constants::electron_charge);


        BoxArray grids = mfs.electron_grid.boxArray();
        DistributionMapping dmap = mfs.electron_grid.DistributionMap();
        int nComp = mfs.electron_grid.nComp();
        int nGhost = mfs.electron_grid.nGrow();

        auto devinfo = MFInfo().SetArena(The_Device_Arena());

        // solution multifab
        MultiFab phi(grids, dmap, 1, 1, devinfo);
        phi.setVal(0.0);

        // Write Dirichlet data into z-lo / z-hi ghost planes
        const Box dom = mfs.geom.Domain();
        const int klo = dom.smallEnd(2), khi = dom.bigEnd(2);

        const Real Lz = mfs.geom.ProbHi(2) - mfs.geom.ProbLo(2);
        const Real phi_bottom = 0.0_rt;
        const Real phi_top    = -ambient_field * Lz;

        // Fill z-lo ghost plane
        for (MFIter mfi(phi, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& vbx = mfi.validbox();
            auto const& arr = phi.array(mfi);

            if (vbx.smallEnd(2) == klo) {
                const Box gbx_lo = amrex::adjCellLo(vbx, 2, 1);
                ParallelFor(gbx_lo, [=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                    arr(i,j,k) = phi_bottom;
                });
            }
            if (vbx.bigEnd(2) == khi) {
                const Box gbx_hi = amrex::adjCellHi(vbx, 2, 1);
                ParallelFor(gbx_hi, [=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                    arr(i,j,k) = phi_top;
                });
            }
        }

        //Gpu::synchronize();

        // Build rhs with zero (no ghosts needed)
        MultiFab rhs(grids, dmap, 1, 0, devinfo);

        MultiFab::Copy(rhs, mfs.pos_ion_grid, 0, 0, nComp, 0);
        MultiFab::Subtract(rhs, mfs.neg_ion_grid, 0, 0, nComp, 0);
        MultiFab::Subtract(rhs, mfs.electron_grid, 0, 0, nComp, 0);

        rhs.mult(unit_charge / permittivity, 0);
        
        amrex::ParallelDescriptor::Barrier(); 

        // Neumann x/y, Dirichlet z
        LPInfo info;
        info.setAgglomeration(false);
        info.setConsolidation(false);
        info.setMaxCoarseningLevel(0);

        MLPoisson lop({mfs.geom}, {grids}, {dmap}, info);
        lop.setDomainBC(
            {AMREX_D_DECL(LinOpBCType::Neumann, LinOpBCType::Neumann, LinOpBCType::Dirichlet)},
            {AMREX_D_DECL(LinOpBCType::Neumann, LinOpBCType::Neumann, LinOpBCType::Dirichlet)}
        );

        // Get Dirichlet data
        lop.setLevelBC(0, &phi);

        // Solve and get E
        MLMG mlmg(lop);

        mlmg.setMaxFmgIter(1);      // one FMG cycle before V-cycles
        mlmg.setMaxIter(100);  
        mlmg.solve({&phi}, {&rhs}, 1e-12, 0.0);

        // Sanity checks for mismatches
        AMREX_ALWAYS_ASSERT(mfs.Ex.nComp()==1 && mfs.Ey.nComp()==1 && mfs.Ez.nComp()==1);
        AMREX_ALWAYS_ASSERT(mfs.Ex.ixType() == IndexType{IntVect(1,0,0)});
        AMREX_ALWAYS_ASSERT(mfs.Ey.ixType() == IndexType{IntVect(0,1,0)});
        AMREX_ALWAYS_ASSERT(mfs.Ez.ixType() == IndexType{IntVect(0,0,1)});
        mfs.Ex.setVal(0.);  mfs.Ey.setVal(0.);  mfs.Ez.setVal(0.);

        // Get E as -gradient of phi
        amrex::Vector<amrex::Array<MultiFab*,AMREX_SPACEDIM>> grads(1);
        grads[0] = { &mfs.Ex, &mfs.Ey, &mfs.Ez };
        mlmg.getGradSolution(grads, LinOpEnumType::Location::FaceCenter);
        mfs.Ex.mult(-1.0); mfs.Ey.mult(-1.0); mfs.Ez.mult(-1.0);

    }

    // Driver func for accounting for space charge effects
    AMREX_GPU_HOST 
    void spaceCharges(Fabs& mfs_owner, Fabs& mfs_local, ElectronDataPtrs& electron_data, size_t electron_n, 
        IonDataPtrs& ion_data, size_t ion_n, int master, bool leader, bool safe = false) {

        const int rank = amrex::ParallelDescriptor::MyProc();
        bool is_master = (rank == master);

        int ncomp = mfs_local.ncomp;
        int nghost = mfs_local.nghost;

        // Zero all arrays for safety
        mfs_local.electron_grid.setVal(0.);
        mfs_local.pos_ion_grid.setVal(0.);
        mfs_local.neg_ion_grid.setVal(0.);
        mfs_local.Ex.setVal(0.);
        mfs_local.Ey.setVal(0.);
        mfs_local.Ez.setVal(0.);

        mfs_owner.electron_grid.setVal(0.);
        mfs_owner.pos_ion_grid.setVal(0.);
        mfs_owner.neg_ion_grid.setVal(0.);
        mfs_owner.Ex.setVal(0.);
        mfs_owner.Ey.setVal(0.);
        mfs_owner.Ez.setVal(0.);
   
        // Deposit charge
        Deposit::cic(mfs_local, electron_data, electron_n, ion_data, ion_n);

        MPI_Barrier(MPI_COMM_WORLD);

        if (safe) checkChargeNeutrality(mfs_local, rank);

        // Gather charge to master
        Distribute::Gather::gatherCharge(mfs_local, mfs_owner, master);

        // Solve for the potential
        // The solver with subcommunicator is 
        // MUCH faster. But not as thoroughly debugged.
        if (safe) { solver(mfs_owner, is_master);  } 
        else { solverSubComm(mfs_owner, master); }

        MPI_Barrier(MPI_COMM_WORLD); // Ensure all ranks finish

        // add leader field, if using
       if (leader) Leader::superpose(mfs_local);

        // Broadcast fields to all ranks
        Distribute::Scatter::broadcastSimple(mfs_owner, mfs_local, master, false);

        MPI_Barrier(MPI_COMM_WORLD); // Ensure all ranks finish

        // Set field onto particles
        Field::pushToParticles(mfs_local, electron_data, electron_n);



    }





}
