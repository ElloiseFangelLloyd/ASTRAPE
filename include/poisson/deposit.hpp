#pragma once
#include <cmath>
#include <omp.h>
#include <AMReX_MultiFab.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>
#include <cassert>
#include "../init_conditions.hpp"
#include "../constants.hpp"
#include "../electron.hpp"
#include "../ion.hpp"
#include "fabs.hpp"

using namespace amrex;

// For depositing electrons and ions onto the grid
namespace Deposit {

    // Tiny handy struct 
    // a single point in 3D space
    // Grid and physical coords
    struct Point {
        int i;
        int j;
        int k;
        double x;
        double y;
        double z;

        AMREX_GPU_HOST_DEVICE Point(double x, double y, double z) : x(x), y(y), z(z) {}
    };

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void getGridPos(Point& p, GeometryData const& g) {
        const Real* dx = g.CellSize();
        const Real* plo = g.ProbLo();        // get origin

        p.i = static_cast<int>(amrex::Math::floor((p.x - plo[0]) / dx[0]));
        p.j = static_cast<int>(amrex::Math::floor((p.y - plo[1]) / dx[1]));
        p.k = static_cast<int>(amrex::Math::floor((p.z - plo[2]) / dx[2]));
    }


    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    double computeDensity(double true_pos, double cell_center_pos, double vol) {
        double rho = 1. - std::abs(cell_center_pos - true_pos);
        return rho / vol;
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    double w1d(double x, double xc, double dx)
    {
        // Dimensionless CIC weight in 1-D: w = max(0, 1 - |x - xc|/dx)
        double r = amrex::Math::abs(x - xc) / dx;
        return (r < 1.0) ? (1.0 - r) : 0.0;
    }
    
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void interpolate(Array4<Real> const& grid, const Point& p, double weight,
                    GeometryData const& g) {

        const Real* dx = g.CellSize();
        const double vol = dx[0]*dx[1]*dx[2];

        const int ilo = g.Domain().smallEnd(0);
        const int jlo = g.Domain().smallEnd(1);
        const int klo = g.Domain().smallEnd(2);
        const int ihi = g.Domain().bigEnd(0);
        const int jhi = g.Domain().bigEnd(1);
        const int khi = g.Domain().bigEnd(2);

        const int i = p.i, j = p.j, k = p.k;

        // Neighbor centers
        const double xc[2] = { (i+0.5)*dx[0], (i+1.5)*dx[0] };
        const double yc[2] = { (j+0.5)*dx[1], (j+1.5)*dx[1] };
        const double zc[2] = { (k+0.5)*dx[2], (k+1.5)*dx[2] };

        const double wx[2] = { w1d(p.x, xc[0], dx[0]), w1d(p.x, xc[1], dx[0]) };
        const double wy[2] = { w1d(p.y, yc[0], dx[1]), w1d(p.y, yc[1], dx[1]) };
        const double wz[2] = { w1d(p.z, zc[0], dx[2]), w1d(p.z, zc[1], dx[2]) };

        // Build 8 weights and determine which neighbors are valid
        double w[8] = {
            wx[0]*wy[0]*wz[0],  wx[1]*wy[0]*wz[0],
            wx[1]*wy[1]*wz[0],  wx[1]*wy[0]*wz[1],
            wx[0]*wy[1]*wz[0],  wx[0]*wy[1]*wz[1],
            wx[0]*wy[0]*wz[1],  wx[1]*wy[1]*wz[1]
        };

        int ii[8] = { i, i+1, i+1, i+1, i,   i,   i,   i+1 };
        int jj[8] = { j, j,   j+1, j,   j+1, j+1, j,   j+1 };
        int kk[8] = { k, k,   k,   k+1, k,   k+1, k+1, k+1 };

        double sumW = 0.0;
        for (int s=0; s<8; ++s) {
            const bool valid = (ii[s] >= ilo && ii[s] <= ihi &&
                                jj[s] >= jlo && jj[s] <= jhi &&
                                kk[s] >= klo && kk[s] <= khi);
            if (!valid) { w[s] = 0.0; }
            sumW += w[s];
        }
        if (sumW <= 0.0) return; // nothing to deposit (should be rare)

        const double scale = (weight / vol) / sumW;  // renormalize once

        // Atomic adds
        for (int s = 0; s < 8; s++) {
            if (w[s] == 0.0) continue;
            amrex::Gpu::Atomic::AddNoRet(&grid(ii[s], jj[s], kk[s]), scale * w[s]);
        }
    }

    AMREX_GPU_HOST void mapElectrons(MultiFab &grid, ElectronDataPtrs data, size_t n, 
        GeometryData const& g) {
        // Assume only one FArrayBox per rank
        Array4<Real> grid_arr = grid.array(0);

        amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE (size_t idx)
        {
            if (data.alive[idx] && data.weight[idx] > 0) {
                Point p(data.x[idx], data.y[idx], data.z[idx]);
                getGridPos(p, g);
                interpolate(grid_arr, p, static_cast<double>(data.weight[idx]), g);
            }
        });

    }

    AMREX_GPU_HOST void mapIons(MultiFab& pos_grid, MultiFab& neg_grid, IonDataPtrs data, size_t n,
        GeometryData const& g) {
        // Assume only one FArrayBox per rank
        Array4<Real> pos_arr = pos_grid.array(0);
        Array4<Real> neg_arr = neg_grid.array(0);

        amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE (size_t idx)
        {
            if (data.alive[idx] && data.weight[idx] > 0) {
                Point p(data.x[idx], data.y[idx], data.z[idx]);
                getGridPos(p, g);

                if (data.charge[idx] > 0) {
                    interpolate(pos_arr, p, static_cast<double>(data.weight[idx]), g);
                } else if (data.charge[idx] < 0) {
                    interpolate(neg_arr, p, static_cast<double>(data.weight[idx]), g);
                }
            }
        });

        
    }

    // Driver function
    AMREX_GPU_HOST void cic(Fabs& mfs, ElectronDataPtrs data_e, size_t num_elec, 
        IonDataPtrs data_i, size_t num_ions) {
        
        auto const gdata = mfs.geom.data();

        mapElectrons(mfs.electron_grid, data_e, num_elec, gdata);
        mapIons(mfs.pos_ion_grid, mfs.neg_ion_grid, data_i, num_ions, gdata);


    }



}   // end namespace deposit