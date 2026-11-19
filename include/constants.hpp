#pragma once

// Physical constants
// These do not change during runtime

struct constants {
    static constexpr double hbar = 6.582119569e-16;     // in eV*s
    static constexpr double boltzmann = 1.3806503E-23;      // in J/K
    static constexpr double epsilon0 = 8.8541878176E-12;        // permittivity of air in As/Vm
    static constexpr double electron_charge = -1.602176487E-19;     // C
    static constexpr double electron_volt = 1.602176487E-19;        // J
    static constexpr double electron_mass = 9.10938215E-31;     // kg
    static constexpr double charge_over_mass = electron_charge / electron_mass;     // C/kg
    static constexpr double speed_of_light = 299792458E0;       // m/s
    static constexpr double speed_of_light2 = speed_of_light * speed_of_light;      // m2/s2
    static constexpr float amu = 1.66054E-27;       // kg
    static constexpr float delta = 0.01; // from Moss paper, to use null collision method. no units.

    static constexpr float avogadro = 6.02214076e+23;   // per mol
    static constexpr float molar_mass_dry_air = 28.97e-3;   // kg/mol
    static constexpr float gas_constant = 8.314462618;  // J per K per mol
    static constexpr float torr = 133.322368;   // one torr is this number of pascals
    static constexpr float mmHg = 133.322368;   // one mmHg is this number of pascals
    static constexpr double Td = 1.0e-21;   // for townsend conversion
    
    // For photoionisation
    static constexpr float gamma1 = 2.925e+15; // Hz
    static constexpr float gamma2 = 3.059e+15; // Hz
    static constexpr float K1 = 3.5;
    static constexpr float K2 = 200;
};