#include "../include/move.hpp"

GPU_DEVICE void lorentz(Electron* particle, double collision_time) {

    double acceleration = constants::charge_over_mass * InitConditions::background_field_z;
    
    double x = particle->x;
    double y = particle->y;
    double z = particle->z; 
    double vx = particle->vx; 
    double vy = particle->vy;
    double vz = particle->vz;

    particle->vz += (0.5 * acceleration * collision_time);

    double vhalf = particle->vz;

    particle->x += (particle->vx * collision_time);
    particle->y += (particle->vy * collision_time);
    particle->z += (particle->vz * collision_time);

    particle->vz += (0.5 * acceleration * collision_time);

    assert(!isnan(particle->x));
    assert(!isnan(particle->y));
    assert(!isnan(particle->z));
    assert(!isnan(particle->vz));

}

GPU_DEVICE void leapfrogRelativistic(Electron* electron, double collision_time) {
    double vx = electron->vx;
    double vy = electron->vy;
    double vz = electron->vz;
    double v_magnitude = sqrt(vx * vx + vy * vy + vz * vz);
    double gamma = constants::speed_of_light / sqrt(constants::speed_of_light * constants::speed_of_light - v_magnitude * v_magnitude);

    double ux = vx * gamma;
    double uy = vy * gamma;
    double uz = vz * gamma;

    double u_new_x = ux + constants::charge_over_mass * (collision_time / 2) * electron->Ex;
    double u_new_y = uy + constants::charge_over_mass * (collision_time / 2) * electron->Ey;
    double u_new_z = uz + constants::charge_over_mass * (collision_time / 2) * electron->Ez;

    double u_mag = sqrt(u_new_x * u_new_x + u_new_y * u_new_y + u_new_z * u_new_z);
    double gamma_u = sqrt(1 + (u_mag * u_mag) / (constants::speed_of_light * constants::speed_of_light));

    electron->x += (u_new_x / gamma_u) * collision_time;
    electron->y += (u_new_y / gamma_u) * collision_time;
    electron->z += (u_new_z / gamma_u) * collision_time;

    u_new_x += constants::charge_over_mass * (collision_time / 2) * electron->Ex;
    u_new_y += constants::charge_over_mass * (collision_time / 2) * electron->Ey;
    u_new_z += constants::charge_over_mass * (collision_time / 2) * electron->Ez;

    electron->vx = u_new_x / gamma_u;
    electron->vy = u_new_y / gamma_u;
    electron->vz = u_new_z / gamma_u;

    
    assert(!isnan(electron->x));
    assert(!isnan(electron->y));
    assert(!isnan(electron->z));
    assert(!isnan(electron->vz));



    assert(electron->vx < constants::speed_of_light);
    assert(electron->vy < constants::speed_of_light);
    assert(electron->vz < constants::speed_of_light);





}


GPU_DEVICE void leapfrogClassical(Electron* electron, double collision_time) {

    double vxi = electron->vx;
    double vyi = electron->vy;
    double vzi = electron->vz;

    double x = electron->x;
    double y = electron->y;
    double z = electron->z;

    double vx = electron->vx + (constants::charge_over_mass * (collision_time / 2) * electron->Ex);
    double vy = electron->vy + (constants::charge_over_mass * (collision_time / 2) * electron->Ey);
    double vz = electron->vz + (constants::charge_over_mass * (collision_time / 2) * electron->Ez);

    electron->x += vx * collision_time;
    electron->y += vy * collision_time;
    electron->z += vz * collision_time;

    electron->vx = vx + (constants::charge_over_mass * (collision_time / 2) * electron->Ex);
    electron->vy = vy + (constants::charge_over_mass * (collision_time / 2) * electron->Ey);
    electron->vz = vz + (constants::charge_over_mass * (collision_time / 2) * electron->Ez);

    assert(!isnan(electron->x));
    assert(!isnan(electron->y));
    assert(!isnan(electron->z));
    assert(!isnan(electron->vz));

    if (electron->vx >= constants::speed_of_light || electron->vy >= constants::speed_of_light
        || electron->vz >= constants::speed_of_light) {
            printf("Got bad electron! Position [%f %f %f], V [%f %f %f], E [%f %f %f], time %g, live %d, weight %lu. \n", 
                electron->x, electron->y, electron->z, electron->vx, electron->vy, electron->vz, 
                electron->Ex, electron->Ey, electron->Ez, electron->remaining_time, electron->alive, electron->weight);
        }

    assert(electron->vx < constants::speed_of_light);
    assert(electron->vy < constants::speed_of_light);
    assert(electron->vz < constants::speed_of_light);

}

// Wrapper for whatever approach is used to move particle
GPU_DEVICE void move(Electron* particle, double collision_time) {

    leapfrogClassical(particle, collision_time);
    
}
