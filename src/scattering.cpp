#include "../include/scattering.hpp"

namespace Scattering {

    GPU_DEVICE Angles Isotropic(double vx, double vy, double vz, rng_state_t& state) {
        Angles IsotropicAngles;

        float R1 = rand_float(state);
        float R2 = rand_float(state);

        IsotropicAngles.psi = 2.0 * M_PI * R1;
        IsotropicAngles.chi = acos(1 - 2 * R2);
        IsotropicAngles.theta = acos(vz / sqrt((vx * vx) + (vy * vy) + (vz * vz)));
        IsotropicAngles.phi = atan2(vy, vx);

        return IsotropicAngles;
    }

    GPU_DEVICE Angles Anisotropic(double vx, double vy, double vz, double initial_energy, rng_state_t& state) {
        Angles AnisotropicAngles;

        float R1 = rand_float(state);
        float R2 = rand_float(state);

        AnisotropicAngles.psi = 2.0 * M_PI * R1;
        AnisotropicAngles.chi = acos(1 - (2 * R2 / (1 + 8 * initial_energy * (1 - R2))));
        AnisotropicAngles.theta = acos(vz / sqrt((vx * vx) + (vy * vy) + (vz * vz)));
        AnisotropicAngles.phi = atan2(vy, vx);

        return AnisotropicAngles;
    }

    GPU_DEVICE TwoParticleEmissionAngles Ionization(double energy_scattered, double energy_ejected, float threshold_energy, double incident_energy, 
    double vx, double vy, double vz, rng_state_t& state) {
        float R = rand_float(state);

        TwoParticleEmissionAngles CompleteAngles;
        CompleteAngles.theta = acos(vz / sqrt((vx * vx) + (vy * vy) + (vz * vz)));
        CompleteAngles.phi = atan2(vy, vx);

        CompleteAngles.chi_particle_1 = acos(sqrt((energy_scattered) / (incident_energy - threshold_energy))); 
        CompleteAngles.chi_particle_2 = (M_PI / 2.0) - CompleteAngles.chi_particle_1;
        CompleteAngles.psi_particle_1 = 2.0 * M_PI * R;

        if (CompleteAngles.psi_particle_1 < M_PI) {
            CompleteAngles.psi_particle_2 = CompleteAngles.psi_particle_1 + M_PI;
        } else {
            CompleteAngles.psi_particle_2 = CompleteAngles.psi_particle_1 - M_PI;
        }

        return CompleteAngles;
    }

    GPU_DEVICE Angles ConvertAbsorptionEjectionAngles(Angles& AbsorptionEjectionAngles) {
        Angles NewAngles;
        NewAngles.theta = AbsorptionEjectionAngles.theta;
        NewAngles.phi = AbsorptionEjectionAngles.phi;
        NewAngles.psi = AbsorptionEjectionAngles.psi;
        NewAngles.chi = AbsorptionEjectionAngles.chi;

        return NewAngles;
    }

    GPU_DEVICE Angles ConvertIonizedAngles(TwoParticleEmissionAngles& CompleteAngles, int which_particle) {
        Angles NewAngles;
        NewAngles.theta = CompleteAngles.theta;
        NewAngles.phi = CompleteAngles.phi;

        switch (which_particle) {
            case 0:
                NewAngles.psi = CompleteAngles.psi_particle_1;
                NewAngles.chi = CompleteAngles.chi_particle_1;
                break;
            case 1:
                NewAngles.psi = CompleteAngles.psi_particle_2;
                NewAngles.chi = CompleteAngles.chi_particle_2;
                break;
            default:
                assert(!"Invalid value in switch statement in function: ConvertIonizedAngles.");
        }
        return NewAngles;
    }

    GPU_DEVICE void SetVelocityAfterCollision(Electron* particle, Angles& ScatteredAngles, double vel) {
        double theta = ScatteredAngles.theta;
        double phi = ScatteredAngles.phi;
        double psi = ScatteredAngles.psi;
        double chi = ScatteredAngles.chi;

        particle->vx = vel * (sin(theta) * cos(phi) * cos(chi) + sin(chi) * (cos(theta) * cos(phi) * cos(psi) 
        - sin(phi) * sin(psi)));
        particle->vy = vel * (sin(theta) * sin(phi) * cos(chi) + sin(chi) * (cos(theta) * sin(phi) * cos(psi) 
        + cos(phi) * sin(psi)));
        particle->vz = vel * (cos(theta) * cos(chi) - sin(theta) * sin(chi) * cos(psi));
    }

} // namespace scattering