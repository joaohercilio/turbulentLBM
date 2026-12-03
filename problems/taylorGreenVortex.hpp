#pragma once

#include "../core/definitions.hpp"
#include "../core/input.hpp"
#include "../core/output.hpp"


// ==================================================== Problem definitions and methods


constexpr int NX {512};
constexpr int NY {512};
constexpr int NZ {512};

constexpr double RE {1600};
constexpr dfloat U0 {static_cast<dfloat>(2 * PI / NX)};
constexpr dfloat TAU {static_cast<dfloat>(0.5 + 3 / RE)};
constexpr int N_STEPS {10000};
const double DT_OUT {N_STEPS};

static __global__ void setInitialConditions (dfloat* moments, int NX, int NY, int NZ, dfloat TAU)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    const int x = bx * BLOCK_SIZE_X + tx;
    const int y = by * BLOCK_SIZE_Y + ty;
    const int z = bz * BLOCK_SIZE_Z + tz;

    if (x >= NX || y >= NY || z >= NZ) return;

    dfloat u0 = U0;
    dfloat k  = 2.0*PI/NX;
    dfloat ux =  u0 * sin(x*k) * cos(y*k) * cos(z*k);
    dfloat uy = -u0 * cos(x*k) * sin(y*k) * cos(z*k);
    dfloat drho = as2 * (u0*u0/16) * (cos(2*k*x) + cos(2*k*y)) * (2 + cos(2*k*z));

    dfloat sxx = u0 * k * cos(k*x) * cos(k*y) * cos(k*z);
    dfloat syy = -sxx;
    dfloat sxz = -0.5 * u0 * k * sin(k*x) * cos(k*y) * sin(k*z);
    dfloat syz =  0.5 * u0 * k * cos(k*x) * sin(k*y) * sin(k*z);

    initMoments(moments, drho, ux, uy, 0, sxx, 0, sxz, syy, syz, 0, NX, NY, NZ, TAU);
}


// ==================================================== Methods called in main


inline void initialize(dfloat* moments, dfloat*, dim3 grid, dim3 block)
{
    createOutputFile(NX, NY, NZ);
    setInitialConditions<<<grid, block>>>(moments, NX, NY, NZ, TAU);
}

inline void boundary(dfloat*) {}

inline void output(const dfloat* moments, dfloat* scratch, double t)
{
    writeFields(moments, scratch, t, NX, NY, NZ);
}


