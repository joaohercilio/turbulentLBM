#pragma once

#include <string>
#include <vector>
#include <highfive/highfive.hpp>

#include "definitions.hpp"
#include "index.hpp"

static const char* const FIELD_NAMES[NUMBER_OF_MOMENTS] = {"drho","ux","uy","uz","sxx","sxy","sxz","syy","syz","szz"};


static __device__ void initMoments(dfloat* m, dfloat drho, dfloat ux, dfloat uy, dfloat uz,
                            dfloat sxx, dfloat sxy, dfloat sxz, dfloat syy, dfloat syz, dfloat szz,
                            const int NX, const int NY, const int NZ, const dfloat TAU)
{
    const dfloat rho = RHO_0 + drho;
    m[momIdxGlobal(DRHO, NX, NY, NZ)] = drho;
    m[momIdxGlobal(JX, NX, NY, NZ)]  = rho * ux;
    m[momIdxGlobal(JY, NX, NY, NZ)]  = rho * uy;
    m[momIdxGlobal(JZ, NX, NY, NZ)]  = rho * uz;

    const dfloat neq_factor = (RHO_0 + drho) * 2 / as2 * (1 - TAU);

    m[momIdxGlobal(PXX, NX, NY, NZ)] = rho * ux * ux + neq_factor * sxx;
    m[momIdxGlobal(PXY, NX, NY, NZ)] = rho * ux * uy + neq_factor * sxy;
    m[momIdxGlobal(PXZ, NX, NY, NZ)] = rho * ux * uz + neq_factor * sxz;
    m[momIdxGlobal(PYY, NX, NY, NZ)] = rho * uy * uy + neq_factor * syy;
    m[momIdxGlobal(PYZ, NX, NY, NZ)] = rho * uy * uz + neq_factor * syz;
    m[momIdxGlobal(PZZ, NX, NY, NZ)] = rho * uz * uz + neq_factor * szz;
}


static __global__ void setInitialConditions(dfloat* moments, const dfloat* fileFields, int NX, int NY, int NZ, dfloat TAU)
{
    const int x = blockIdx.x*BLOCK_SIZE_X + threadIdx.x;
    const int y = blockIdx.y*BLOCK_SIZE_Y + threadIdx.y;
    const int z = blockIdx.z*BLOCK_SIZE_Z + threadIdx.z;
    if (x >= NX || y >= NY || z >= NZ) return;

    const size_t nPoints = static_cast<size_t>(NX) * NY * NZ;
    const size_t idx = (static_cast<size_t>(z) * NY + y) * NX + x;

    initMoments(moments,
            fileFields[0*nPoints + idx], fileFields[1*nPoints + idx], fileFields[2*nPoints + idx],
            fileFields[3*nPoints + idx], fileFields[4*nPoints + idx], fileFields[5*nPoints + idx],
            fileFields[6*nPoints + idx], fileFields[7*nPoints + idx], fileFields[8*nPoints + idx],
            fileFields[9*nPoints + idx], NX, NY, NZ, TAU);
}


inline void loadInitialFieldsFromFile(dfloat* moments, dfloat* deviceFields, dim3 grid, dim3 block, const char* filename, int NX, int NY, int NZ, dfloat TAU)
{
    const size_t nPoints = static_cast<size_t>(NX) * NY * NZ;

    std::vector<dfloat> hostField(nPoints);

    HighFive::File file(filename, HighFive::File::ReadOnly);
    for (int mId = 0; mId < NUMBER_OF_MOMENTS; mId++) {
        // load to host vector
        file.getDataSet(std::string("VTKHDF/PointData/") + FIELD_NAMES[mId]).read_raw(hostField.data());
        if (mId >= 4) for (auto& v : hostField) v *= 2 * PI / NX;   // s_ij: 2*pi domain -> lattice time
        // copy from host to device
        cuda_CHECK(cudaMemcpy(deviceFields + mId*nPoints, hostField.data(), nPoints*sizeof(dfloat), cudaMemcpyHostToDevice));
    }

    setInitialConditions<<<grid, block>>>(moments, deviceFields, NX, NY, NZ, TAU);
    cuda_CHECK(cudaGetLastError());
    cuda_CHECK(cudaDeviceSynchronize());
}
