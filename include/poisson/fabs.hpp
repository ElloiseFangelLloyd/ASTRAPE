#pragma once
#include <cmath>
#include <AMReX_MultiFab.H>
#include <AMReX_IntVect.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>
#include <cassert>
#include "../init_conditions.hpp"


using namespace amrex;

struct Fabs {

    int ncomp;
    int nghost;

    IntVect dom_lo;
    IntVect dom_hi;
    Box domain;
    BoxArray ba;
    DistributionMapping dm;

    RealBox rb;
    Geometry geom;

    MultiFab electron_grid;
    MultiFab pos_ion_grid;
    MultiFab neg_ion_grid;
    MultiFab Ex;
    MultiFab Ey;
    MultiFab Ez;

    // Constructor with custom distributionmapping logic
    AMREX_GPU_HOST
    Fabs(int ncomp, int nghost, bool self) : ncomp(ncomp), nghost(nghost){
        dom_lo = IntVect(0,0,0);
        dom_hi = IntVect(InitConditions::sizex-1, InitConditions::sizey-1, InitConditions::sizez-1);
        domain = Box(dom_lo, dom_hi);
        ba = BoxArray(domain);
        ba.maxSize(InitConditions::max_grid_size);

        if (self) {
            amrex::Vector<int> pmap(ba.size(), amrex::ParallelDescriptor::MyProc());
            dm = amrex::DistributionMapping(std::move(pmap));
        } else {
            amrex::Vector<int> pmap(ba.size(), 0);
            dm = amrex::DistributionMapping(std::move(pmap));
        }


        rb = RealBox({0.,0.,0.}, {InitConditions::l_x, InitConditions::l_y, InitConditions::l_z});
        geom = Geometry(domain, &rb);

        auto arena = MFInfo().SetArena(The_Device_Arena());

        electron_grid = MultiFab(ba, dm, ncomp, nghost, arena);
        pos_ion_grid = MultiFab(ba, dm, ncomp, nghost, arena);
        neg_ion_grid = MultiFab(ba, dm, ncomp, nghost, arena);

        IndexType x_face(IntVect(1,0,0)), y_face(IntVect(0,1,0)), z_face(IntVect(0,0,1));
        Ex = MultiFab(amrex::convert(ba, x_face), dm, ncomp, nghost, arena);
        Ey = MultiFab(amrex::convert(ba, y_face), dm, ncomp, nghost, arena);
        Ez = MultiFab(amrex::convert(ba, z_face), dm, ncomp, nghost, arena);

        Ex.setVal(0.); Ey.setVal(0.); Ez.setVal(InitConditions::background_field_z);
    }


};


