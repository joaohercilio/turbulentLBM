#pragma once

#include <cmath>

#include "../core/definitions.hpp"
#include "../core/output.hpp"
#include "../core/input.hpp"

constexpr int NX {512};
constexpr int NY {512};
constexpr int NZ {512};


constexpr double TAU {0.51};
constexpr double TE {60};

const double DT_OUT {40 * TE / 199};
const int N_STEPS {static_cast<int>(std::ceil(5 * TE))};


inline void initialize(dfloat* moments, dfloat* scratch, dim3 grid, dim3 block)
{
    createOutputFile(NX, NY, NZ);
    loadInitialFieldsFromFile(moments, scratch, grid, block, "initial_0.vtkhdf", NX, NY, NZ, TAU);
}

inline void boundary(dfloat*) {}


inline void output(const dfloat* moments, dfloat* scratch, double t)
{
    writeFields(moments, scratch, t, NX, NY, NZ);
}
