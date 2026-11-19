#pragma once
#include <cmath>
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_Array4.H>
#include <AMReX_REAL.H>
#include <AMReX_Math.H>
#include <AMReX_Dim3.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_GpuTypes.H>
#include <AMReX_IntVect.H>
#include <AMReX_Box.H>
#include <AMReX_MFIter.H>

#include "../init_conditions.hpp"
#include "../constants.hpp"
#include "../electron.hpp"
#include "fabs.hpp"


using namespace amrex;

// For updating a particle's field between collision timesteps

struct Fields {
    // Face-centered (staggered) arrays
    amrex::Array4<Real const> ex; // nodal in x, centered in y,z
    amrex::Array4<Real const> ey; // nodal in y, centered in x,z
    amrex::Array4<Real const> ez; // nodal in z, centered in x,y

    // Geometry
    amrex::GpuArray<Real,3> prob_lo;   // physical lower corner
    amrex::GpuArray<Real,3> prob_hi;   // physical upper corner
    amrex::GpuArray<Real,3> inv_dx;    // 1/dx, 1/dy, 1/dz

    // Index-space bounds for each underlying FArrayBox (including grows)
    amrex::GpuArray<int,3> ex_lo, ex_hi;
    amrex::GpuArray<int,3> ey_lo, ey_hi;
    amrex::GpuArray<int,3> ez_lo, ez_hi;
};

// Build once per Poisson step (host)
AMREX_FORCE_INLINE AMREX_GPU_HOST 
Fields make_fields(Fabs& f) {
    
    Fields fd{};

    fd.prob_lo = f.geom.ProbLoArray();
    fd.prob_hi = f.geom.ProbHiArray();
    fd.inv_dx  = f.geom.InvCellSizeArray();

    // We have a single FAB per MultiFab 
    {
        amrex::MFIter mfi(f.Ex, amrex::TilingIfNotGPU());
        fd.ex = f.Ex.const_array(mfi);
        amrex::Box bx = amrex::grow(f.Ex[mfi].box(), f.Ex.nGrow());
        auto lo = bx.smallEnd();
        auto hi = bx.bigEnd();
        fd.ex_lo = { lo[0], lo[1], lo[2] };
        fd.ex_hi = { hi[0], hi[1], hi[2] };

    }
    {
        amrex::MFIter mfi(f.Ey, amrex::TilingIfNotGPU());
        fd.ey = f.Ey.const_array(mfi);
        amrex::Box bx = amrex::grow(f.Ey[mfi].box(), f.Ey.nGrow());
        auto lo = bx.smallEnd(); auto hi = bx.bigEnd();
        fd.ey_lo = { lo[0], lo[1], lo[2] };
        fd.ey_hi = { hi[0], hi[1], hi[2] };
    }
    {
        amrex::MFIter mfi(f.Ez, amrex::TilingIfNotGPU());
        fd.ez = f.Ez.const_array(mfi);
        amrex::Box bx = amrex::grow(f.Ez[mfi].box(), f.Ez.nGrow());
        auto lo = bx.smallEnd(); auto hi = bx.bigEnd();
        fd.ez_lo = { lo[0], lo[1], lo[2] };
        fd.ez_hi = { hi[0], hi[1], hi[2] };
    }

    return fd;
}


namespace Field {

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    int index(int i, int j, int k) {
        // For 1D indexing in 3D space
        return i + InitConditions::sizex * (j + InitConditions::sizey * k);
    }    

    inline void pushToParticles(Fabs& mfs, ElectronDataPtrs& data, size_t n){

        // For each particle, interpolate the field at its precise 
        // location then set the field onto it

        MFIter mfi(mfs.Ex);

        Array4<Real> const &ex = mfs.Ex.array(mfi);
        Array4<Real> const &ey = mfs.Ey.array(mfi);
        Array4<Real> const &ez = mfs.Ez.array(mfi);


        const auto dr  = mfs.geom.CellSizeArray();

        Real dx = dr[0];
        Real dy = dr[1];
        Real dz = dr[2];

        const auto plo = mfs.geom.ProbLoArray();
        const auto phi = mfs.geom.ProbHiArray();

        const auto dom = mfs.geom.Domain();
        const int nx = dom.length(0);
        const int ny = dom.length(1);
        const int nz = dom.length(2);

        amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE (size_t index)
        {

            if (data.alive[index] && data.weight[index] > 0) {
                int idX = floor(data.x[index] / dx);
                int idY = floor(data.y[index] / dy);
                int idZ = floor(data.z[index] / dz);

                // lower bound of the gridcell
                double lX = idX * dx + (dx/2);
                double lY = idY * dy + (dy/2);
                double lZ = idZ * dz + (dz/2);

                // to see if we are outside the bounds
                bool x_boundary = idX >= nx || idX < 0;
                bool y_boundary = idY >= ny || idY < 0;
                bool z_boundary = idZ >= nz || idZ < 0;

  
                if(x_boundary || y_boundary || z_boundary) {
                    data.Ex[index] = 0; data.Ey[index] = 0; data.Ez[index] = 0;
                    data.alive[index] = false; data.weight[index] = 0;

                    printf("killing particle %zu with pos [%f %f %f], [%d %d %d] \n", 
                    index, data.x[index], data.y[index], data.z[index], idX, idY, idZ);
                 } else {
                    data.Ex[index] = linearInterpolation(lX, ex(idX, idY, idZ), lX+dx, 
                    ex(idX+1, idY, idZ), data.x[index]);
                    
                    data.Ey[index] = linearInterpolation(lY, ey(idX, idY, idZ), lY+dy, 
                    ey(idX, idY+1, idZ), data.y[index]);

                    data.Ez[index] = linearInterpolation(lZ, ez(idX, idY, idZ), lZ+dz, 
                    ez(idX, idY, idZ+1), data.z[index]);
                }

            }

        });

    } 

    // --------- helpers ---------
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    bool out_of_bounds (Fields const& f, Real x, Real y, Real z) noexcept {
        return (x < f.prob_lo[0] || x >= f.prob_hi[0] ||
                y < f.prob_lo[1] || y >= f.prob_hi[1] ||
                z < f.prob_lo[2] || z >= f.prob_hi[2]);
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    int clamp_low (int i0, int lo, int hi_inclusive) noexcept {
        // we need i0..i0+1 valid → clamp i0 ∈ [lo, hi-1]
        int hi_minus_1 = hi_inclusive - 1;
        if (i0 < lo) return lo;
        if (i0 > hi_minus_1) return hi_minus_1;
        return i0;
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real trilerp8 (Real v000, Real v100, Real v010, Real v110,
                Real v001, Real v101, Real v011, Real v111,
                Real fx, Real fy, Real fz) noexcept {
        Real wx0 = Real(1) - fx, wy0 = Real(1) - fy, wz0 = Real(1) - fz;
        Real c00 = wx0*v000 + fx*v100;
        Real c10 = wx0*v010 + fx*v110;
        Real c01 = wx0*v001 + fx*v101;
        Real c11 = wx0*v011 + fx*v111;
        Real c0  = wy0*c00 + fy*c10;
        Real c1  = wy0*c01 + fy*c11;
        return wz0*c0 + fz*c1;
    }

    // Normalize physical space to index space
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void to_index_space(Fields const& f, Real x, Real y, Real z,
                        Real& rx, Real& ry, Real& rz) noexcept {
        rx = (x - f.prob_lo[0]) * f.inv_dx[0];
        ry = (y - f.prob_lo[1]) * f.inv_dx[1];
        rz = (z - f.prob_lo[2]) * f.inv_dx[2];
    }

    // --------- CIC gather for each component ---------

    // Ex: nodal in x (no 0.5), centered in y,z (−0.5)
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real gather_ex_cic (Fields const& f, Real x, Real y, Real z) noexcept {
        Real rx, ry, rz; to_index_space(f, x,y,z, rx,ry,rz);

        // x nodal
        int i0 = amrex::Math::floor(rx);
        Real fx = rx - Real(i0);
        i0 = clamp_low(i0, f.ex_lo[0], f.ex_hi[0]);
        int i1 = i0 + 1;

        // y cell-centered
        Real ryc = ry - Real(0.5);
        int j0 = amrex::Math::floor(ryc);
        Real fy = ryc - Real(j0);
        j0 = clamp_low(j0, f.ex_lo[1], f.ex_hi[1]);
        int j1 = j0 + 1;

        // z cell-centered
        Real rzc = rz - Real(0.5);
        int k0 = amrex::Math::floor(rzc);
        Real fz = rzc - Real(k0);
        k0 = clamp_low(k0, f.ex_lo[2], f.ex_hi[2]);
        int k1 = k0 + 1;

        Real v000 = f.ex(i0,j0,k0);
        Real v100 = f.ex(i1,j0,k0);
        Real v010 = f.ex(i0,j1,k0);
        Real v110 = f.ex(i1,j1,k0);
        Real v001 = f.ex(i0,j0,k1);
        Real v101 = f.ex(i1,j0,k1);
        Real v011 = f.ex(i0,j1,k1);
        Real v111 = f.ex(i1,j1,k1);
        
        return trilerp8(v000,v100,v010,v110,v001,v101,v011,v111, fx,fy,fz);
    }

    // Ey: nodal in y, centered in x,z
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real gather_ey_cic (Fields const& f, Real x, Real y, Real z) noexcept {
        Real rx, ry, rz; to_index_space(f, x,y,z, rx,ry,rz);

        // x cell-centered
        Real rxc = rx - Real(0.5);
        int i0 = amrex::Math::floor(rxc);
        Real fx = rxc - Real(i0);
        i0 = clamp_low(i0, f.ey_lo[0], f.ey_hi[0]);
        int i1 = i0 + 1;

        // y nodal
        int j0 = amrex::Math::floor(ry);
        Real fy = ry - Real(j0);
        j0 = clamp_low(j0, f.ey_lo[1], f.ey_hi[1]);
        int j1 = j0 + 1;

        // z cell-centered
        Real rzc = rz - Real(0.5);
        int k0 = amrex::Math::floor(rzc);
        Real fz = rzc - Real(k0);
        k0 = clamp_low(k0, f.ey_lo[2], f.ey_hi[2]);
        int k1 = k0 + 1;

        Real v000 = f.ey(i0,j0,k0);
        Real v100 = f.ey(i1,j0,k0);
        Real v010 = f.ey(i0,j1,k0);
        Real v110 = f.ey(i1,j1,k0);
        Real v001 = f.ey(i0,j0,k1);
        Real v101 = f.ey(i1,j0,k1);
        Real v011 = f.ey(i0,j1,k1);
        Real v111 = f.ey(i1,j1,k1);
        
        return trilerp8(v000,v100,v010,v110,v001,v101,v011,v111, fx,fy,fz);
    }

    // Ez: nodal in z, centered in x,y
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real gather_ez_cic (Fields const& f, Real x, Real y, Real z) noexcept {
        Real rx, ry, rz; to_index_space(f, x,y,z, rx,ry,rz);

        // x cell-centered
        Real rxc = rx - Real(0.5);
        int i0 = amrex::Math::floor(rxc);
        Real fx = rxc - Real(i0);
        i0 = clamp_low(i0, f.ez_lo[0], f.ez_hi[0]);
        int i1 = i0 + 1;

        // y cell-centered
        Real ryc = ry - Real(0.5);
        int j0 = amrex::Math::floor(ryc);
        Real fy = ryc - Real(j0);
        j0 = clamp_low(j0, f.ez_lo[1], f.ez_hi[1]);
        int j1 = j0 + 1;

        // z nodal
        int k0 = amrex::Math::floor(rz);
        Real fz = rz - Real(k0);
        k0 = clamp_low(k0, f.ez_lo[2], f.ez_hi[2]);
        int k1 = k0 + 1;

        Real v000 = f.ez(i0,j0,k0);
        Real v100 = f.ez(i1,j0,k0);
        Real v010 = f.ez(i0,j1,k0);
        Real v110 = f.ez(i1,j1,k0);
        Real v001 = f.ez(i0,j0,k1);
        Real v101 = f.ez(i1,j0,k1);
        Real v011 = f.ez(i0,j1,k1);
        Real v111 = f.ez(i1,j1,k1);
        
        return trilerp8(v000,v100,v010,v110,v001,v101,v011,v111, fx,fy,fz);
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void gather (Fields const& f, Electron* e) noexcept {

        // For getting new fields between collision timesteps
        e->Ex = gather_ex_cic(f, e->x, e->y, e->z);
        e->Ey = gather_ey_cic(f, e->x, e->y, e->z);
        e->Ez = gather_ez_cic(f, e->x, e->y, e->z);
        
 
    }




}




