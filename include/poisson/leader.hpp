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

#include "fabs.hpp"
#include "../init_conditions.hpp"

// Check this code before using!!


using namespace amrex;

// All terminology, coords, etc in this file taken from 
// DOI: 10.1002/2014JD022229


namespace Leader {

    struct LeaderGeom {

        // Long half-axis
        Real a; 

        // Small half-axis
        Real b;

        // Coords origin OF THE LEADER
        Real ox;
        Real oy;
        Real oz;

        AMREX_GPU_HOST
        LeaderGeom() : a(InitConditions::leader_a), b(InitConditions::leader_b), 
            ox(InitConditions::leader_ox), oy(InitConditions::leader_oy), oz(InitConditions::leader_oz) {}

    };

    struct Coord {

        // For a given point in space

        Real x;
        Real y;
        Real z;

    };

    struct Field {

        Real Ex;
        Real Ey;
        Real Ez;

    };



    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE 
    Real elliptical(LeaderGeom l, Coord c) {

        // Solve the papers Eq. A3

        // For reading clarity
        Real a2 = l.a * l.a;
        Real b2 = l.b * l.b;
        Real z2 = c.z * c.z;

        // Radius squared
        Real rad2 = (c.x * c.x) + (c.y * c.y);

        Real prefac = - a2 - b2 + z2 + rad2;

        Real sqrt_term_1 = - a2 - b2 + z2 + rad2;
        Real sqrt_term_2 = -(a2 * b2) + (b2 * z2) + (a2 * rad2);

        Real xi = 0.5 * (prefac + sqrt((sqrt_term_1 * sqrt_term_1) + 4 * sqrt_term_2));
        

        return xi;
    }

    // This math is long 
    // Split it up to make it clearer 
    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE 
    Field fieldAtPos(LeaderGeom l, Coord c) {

        Real radius = sqrt(c.x * c.x + c.y * c.y);

        Real term = -l.a*l.a - l.b*l.b + c.z*c.z + radius*radius;

        Real xi = elliptical(l, c);

        Real E_amb = magnitude(InitConditions::background_field_x, 
            InitConditions::background_field_y, InitConditions::background_field_z);

        // Common denom
        Real denom_1 = 
            2.0 / ((l.a*l.a - l.b*l.b) * l.a) + 
            1.0 / pow(sqrt(l.a*l.a - l.b*l.b), 3) * 
            log( (l.a - sqrt(l.a*l.a - l.b*l.b)) / 
                (l.a + sqrt(l.a*l.a - l.b*l.b)) );

        // Second common denom
        Real denom_2 = 
            pow(sqrt(xi + l.a * l.a), 3) * (xi + l.b*l.b );

        // Common sqrt term
        Real vec = sqrt((term * term) + 
            4.0 * (-l.a*l.a*l.b*l.b + l.b*l.b*c.z*c.z + 
            l.a*l.a*radius*radius));

        Real Ex = 
                -E_amb * c.z / denom_2 * 
                (1.0 / denom_1) * 
                (c.x + c.x * (l.a * l.a - l.b * l.b + c.z * c.z 
                + radius*radius) / vec);

        Real Ey = 
                -E_amb * c.z / denom_2 * 
                (1.0 / denom_1) * 
                (c.y + c.y * (l.a * l.a - l.b * l.b + c.z * c.z 
                + radius*radius) / vec);


        Real Ez =
            E_amb * (
                1.0
                - (
                    (2.0 * sqrt(l.a*l.a - l.b*l.b)) / sqrt(xi + l.a*l.a)
                    + log(
                        (sqrt(xi + l.a*l.a) - sqrt(l.a*l.a - l.b*l.b)) /
                        (sqrt(xi + l.a*l.a) + sqrt(l.a*l.a - l.b*l.b))
                    )
                ) /
                (
                    (2.0 * sqrt(l.a*l.a - l.b*l.b)) / l.a
                    + log(
                        (l.a - sqrt(l.a*l.a - l.b*l.b)) /
                        (l.a + sqrt(l.a*l.a - l.b*l.b))
                    )
                )
            )
            -
            E_amb * c.z / denom_1
            * (1.0 / denom_2)
            * ( c.z + c.z * (-l.a*l.a + l.b*l.b + c.z*c.z + radius*radius) / vec );

        Field f = {Ex, Ey, Ez};

        return f;
                    
        

    }

    AMREX_FORCE_INLINE AMREX_GPU_HOST_DEVICE 
    void superpose(Fabs& mfs) {

        LeaderGeom l = LeaderGeom();

        Real E_amb = magnitude(InitConditions::background_field_x, 
                InitConditions::background_field_y, InitConditions::background_field_z);

        for(MFIter mfi(mfs.Ex); mfi.isValid(); ++mfi){

            // Relevant params
            const auto dr  = mfs.geom.CellSizeArray();
            Real dx = dr[0];
            Real dy = dr[1];
            Real dz = dr[2];
   
            // To iterate over
            const Box& bx = mfi.validbox();
            const Array4<Real>& Ex_array = mfs.Ex.array(mfi);
            const Array4<Real>& Ey_array = mfs.Ey.array(mfi);
            const Array4<Real>& Ez_array = mfs.Ez.array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k){

                // We need length in physical space
                // Want cell centres, check this? 
                Coord c = {(i+0.5) * dx, (j+0.5) * dy, (k+0.5) * dz};
                // Adjust for origin
                c.x -= l.ox;
                c.y -= l.oy;
                c.z -= l.oz;

                // Calc field
                Field f = fieldAtPos(l, c);

                // Set field onto multifabs
                Ex_array(i,j,k) += f.Ex;
                Ey_array(i,j,k) += f.Ey;
                Ez_array(i,j,k) += f.Ez;

                // To avoid adding the amb field twice 
                // (once here and once in the solver, enforced by potential)
                // we subtract it now 
                Ex_array(i,j,k) -= E_amb;
                Ey_array(i,j,k) -= E_amb;
                Ez_array(i,j,k) -= E_amb;
                // If not also solving Poisson's eq, comment out the above 

            });
        }

    }


}