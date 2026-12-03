#pragma once


#include "definitions.hpp"
#include "index.hpp"

#include "../lattice/lattice.hpp"


static __device__ void initMoments(dfloat* m, dfloat drho, dfloat ux, dfloat uy, dfloat uz,
                            dfloat sxx, dfloat sxy, dfloat sxz, dfloat syy, dfloat syz, dfloat szz,
                            const int NX, const int NY, const int NZ, const dfloat TAU)
{
    const dfloat rho = RHO_0 + drho;
    m[momIdxGlobal(DRHO, NX, NY, NZ)] = drho;
    m[momIdxGlobal(JX, NX, NY, NZ)]  = rho * ux;
    m[momIdxGlobal(JY, NX, NY, NZ)]  = rho * uy;
    m[momIdxGlobal(JZ, NX, NY, NZ)]  = rho * uz;

    const dfloat viscous = (RHO_0 + drho) * 2 / as2 * (1 - TAU);

    m[momIdxGlobal(PXX, NX, NY, NZ)] = rho * ux * ux + viscous * sxx;
    m[momIdxGlobal(PXY, NX, NY, NZ)] = rho * ux * uy + viscous * sxy;
    m[momIdxGlobal(PXZ, NX, NY, NZ)] = rho * ux * uz + viscous * sxz;
    m[momIdxGlobal(PYY, NX, NY, NZ)] = rho * uy * uy + viscous * syy;
    m[momIdxGlobal(PYZ, NX, NY, NZ)] = rho * uy * uz + viscous * syz;
    m[momIdxGlobal(PZZ, NX, NY, NZ)] = rho * uz * uz + viscous * szz;
}


static __device__ __forceinline__ void loadPlane
    (const dfloat* momentsA, dfloat* m, dfloat* mh,
     const int x, const int y, const int hgx, const int hgy, const bool hasHalo,
     int gz, const int NX, const int NY, const int NZ)
{
    gz += (gz < 0) ? NZ : (gz >= NZ) ? -NZ : 0; // correct indices at the domain boundaries
                                                // (periodic)

    // load moments from global memory to local registers
    const size_t node = nodeIdxGlobal(x, y, gz, NX, NY, NZ);
    #pragma unroll
    for (int i = 0; i < NUMBER_OF_MOMENTS; ++i)
        m[i] = momentsA[node + i * BLOCK_VOL];

    // load moments from global memory halos to local registers
    if (hasHalo)
    {
        const size_t halo = nodeIdxGlobal(hgx, hgy, gz, NX, NY, NZ);
        #pragma unroll
        for (int i = 0; i < NUMBER_OF_MOMENTS; ++i)
            mh[i] = momentsA[halo + i * BLOCK_VOL];
    }
}


static __device__ __forceinline__ void reconstructToShared
    (dfloat* s, const dfloat* m, const dfloat* mh,
     const int tx, const int ty, const bool hasHalo, const int hx, const int hy)
{
    #pragma unroll
    for (int k = 0; k < NUMBER_OF_VELOCITIES; ++k)
        s[sharedIdx(k, ty + 1, tx + 1)] = reconstructPopulation(k, m[DRHO], m[JX], m[JY], m[JZ], m[PXX], m[PXY], m[PXZ], m[PYY], m[PYZ], m[PZZ]);
                       // +1 -> t = 0 is halo

    if (!hasHalo) return;

    // Halo treatment
    const int inwardCy = (hy == 0) ? 1 : (hy == HY - 1) ? -1 : 0;
    const int inwardCx = (hx == 0) ? 1 : (hx == HX - 1) ? -1 : 0;

    #pragma unroll
    for (int k = 0; k < NUMBER_OF_VELOCITIES; ++k)
    {
        const bool inwardHalo = (inwardCy != 0) ? (cy[k] == inwardCy) : (cx[k] == inwardCx);
        if (inwardHalo)
            s[sharedIdx(k, hy, hx)] = reconstructPopulation(k, mh[DRHO], mh[JX], mh[JY], mh[JZ], mh[PXX], mh[PXY], mh[PXZ], mh[PYY], mh[PYZ], mh[PZZ]);
    }
}


static __device__ __forceinline__ void addTerm(dfloat& sum, const int c, const dfloat f)
{
    if      (c ==  1) sum += f;
    else if (c == -1) sum -= f;
}


constexpr int KERNEL_SMEM {static_cast<int>(sizeof(dfloat)) * NUMBER_OF_VELOCITIES * HY * HX};

// Each block is responsible for a "bigger block" with dimensions (BX, BY, Z_CHUNCK), but operates
// only at a layer (BX , BY)

static __global__ void kernel
    (const dfloat* momentsA, dfloat* momentsB,
    const int NX, const int NY, const int NZ,
    const dfloat OMEGA_EQ, const dfloat OMEGA_NEQ)
{
    constexpr int HALO_VOL {2 * HX + 2 * BLOCK_SIZE_Y};
    static_assert(HALO_VOL <= BLOCK_VOL);

    extern __shared__ dfloat s[];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int bx = blockIdx.x, by = blockIdx.y;

    const int z0 = blockIdx.z * Z_CHUNK;
    const int tid = tx + BLOCK_SIZE_X * ty;

    const int x = bx * BLOCK_SIZE_X + tx;
    const int y = by * BLOCK_SIZE_Y + ty;

    // ============ HALO INDICES ATRIBUTION
    // A part of the threads (the ones that have tid < HALO_VOL) are responsible for one halo
    // cell copy to the shared memory.

    //               hx=0  1   2   3   4   5

    // hy=5  (up)      6   7   8   9  10  11
    // hy=4           15   .   .   .   .  19
    // hy=3           14   .   .   .   .  18
    // hy=2           13   .   .   .   .  17
    // hy=1           12   .   .   .   .  16
    // hy=0  (down)    0   1   2   3   4   5

    //                (left)           (right)

    const bool hasHalo = tid < HALO_VOL;

    int hx = 0, hy = 0;
    if      (tid < HX)                 {hy = 0;      hx = tid;}                 // downard line
    else if (tid < 2*HX)               {hy = HY - 1; hx = tid - HX;}            // upward line
    else if (tid < 2*HX + BLOCK_SIZE_Y){hx = 0;      hy = 1 + tid - 2*HX;}      // left column
    else if (tid < HALO_VOL)           {hx = HX - 1; hy = 1 + tid - 2*HX - BLOCK_SIZE_Y;} // right column

    int hgx = bx * BLOCK_SIZE_X + hx - 1; // global halo index
    int hgy = by * BLOCK_SIZE_Y + hy - 1;

    hgx += (hgx < 0) ? NX : (hgx >= NX) ? -NX : 0; // correct indices at the domain boundaries
    hgy += (hgy < 0) ? NY : (hgy >= NY) ? -NY : 0; // (periodic)

    // thread registers
    dfloat m[NUMBER_OF_MOMENTS], mh[NUMBER_OF_MOMENTS];
    dfloat f0[NUMBER_OF_VELOCITIES], f1[NUMBER_OF_VELOCITIES], f2[NUMBER_OF_VELOCITIES];

    // number of planes this block processes
    const int numPlanes = min(Z_CHUNK, NZ - z0);

    // load first plane to m, mh (local registers)
    loadPlane(momentsA, m, mh, x, y, hgx, hgy, hasHalo, z0 - 1, NX, NY, NZ);

    // iterate over all planes
    for (int p = -1; p <= numPlanes; ++p)
    {
        // reconstruct populations to shared memory
        reconstructToShared(s, m, mh, tx, ty, hasHalo, hx, hy);
        // wait until all threads have written to shared memory
        __syncthreads();

        // load current plane to m, mh
        if (p < numPlanes) loadPlane(momentsA, m, mh, x, y, hgx, hgy, hasHalo, z0 + p + 1, NX, NY, NZ);

        // streaming
        #pragma unroll
        for (int k = 0; k < NUMBER_OF_VELOCITIES; ++k)
        {
            int idx = sharedIdx(k, ty + 1 - cy[k], tx + 1 - cx[k]); // streaming on xy plane
            const dfloat fk = s[idx];
            if      (cz[k] ==  1) f2[k] = fk;
            else if (cz[k] ==  0) f1[k] = fk;
            else                  f0[k] = fk;
        }

        if (p >= 1)
        {
            dfloat drho {0}, jx {0}, jy {0}, jz {0}, pxx {0}, pxy {0}, pxz {0}, pyy {0}, pyz {0}, pzz {0};

            #pragma unroll
            for (int k = 0; k < NUMBER_OF_VELOCITIES; ++k)
            {
                const dfloat fk = f0[k];

                drho += fk;
                addTerm(jx,  cx[k],         fk);    // jx  += fk *  cx[k];
                addTerm(jy,  cy[k],         fk);    // jy  += fk *  cy[k];
                addTerm(jz,  cz[k],         fk);    // jz  += fk *  cz[k];
                addTerm(pxx, cx[k] * cx[k], fk);    // pxx += fk * (cx[k] * cx[k] - 1/3);  
                addTerm(pxy, cx[k] * cy[k], fk);    // pxy += fk *  cx[k] * cy[k];
                addTerm(pxz, cx[k] * cz[k], fk);    // pxz += fk *  cx[k] * cz[k];
                addTerm(pyy, cy[k] * cy[k], fk);    // pyy += fk * (cy[k] * cy[k] - 1/3); 
                addTerm(pyz, cy[k] * cz[k], fk);    // pyz += fk *  cy[k] * cz[k];
                addTerm(pzz, cz[k] * cz[k], fk);    // pzz += fk * (cz[k] * cz[k] - 1/3); 
            }

            pxx -= drho * static_cast<dfloat>(1.0/3.0);    // sum(-fk/3) = -drho/3
            pyy -= drho * static_cast<dfloat>(1.0/3.0);
            pzz -= drho * static_cast<dfloat>(1.0/3.0);

            const dfloat rho = drho + RHO_0;
            const dfloat invRho = 1 / rho;

            pxx = OMEGA_NEQ * pxx + OMEGA_EQ * jx * jx * invRho;
            pxy = OMEGA_NEQ * pxy + OMEGA_EQ * jx * jy * invRho;
            pxz = OMEGA_NEQ * pxz + OMEGA_EQ * jx * jz * invRho;
            pyy = OMEGA_NEQ * pyy + OMEGA_EQ * jy * jy * invRho;
            pyz = OMEGA_NEQ * pyz + OMEGA_EQ * jy * jz * invRho;
            pzz = OMEGA_NEQ * pzz + OMEGA_EQ * jz * jz * invRho;

            const int z = z0 + p - 1;

            const size_t base = momIdxGlobal(0, x, y, z, NX, NY, NZ);

            momentsB[base + DRHO * BLOCK_VOL] = drho;
            momentsB[base + JX  * BLOCK_VOL] = jx;
            momentsB[base + JY  * BLOCK_VOL] = jy;
            momentsB[base + JZ  * BLOCK_VOL] = jz;
            momentsB[base + PXX * BLOCK_VOL] = pxx;
            momentsB[base + PXY * BLOCK_VOL] = pxy;
            momentsB[base + PXZ * BLOCK_VOL] = pxz;
            momentsB[base + PYY * BLOCK_VOL] = pyy;
            momentsB[base + PYZ * BLOCK_VOL] = pyz;
            momentsB[base + PZZ * BLOCK_VOL] = pzz;
        }

        #pragma unroll
        for (int k = 0; k < NUMBER_OF_VELOCITIES; ++k)
        {
            if (cz[k] != -1) f0[k] = f1[k];
            if (cz[k] ==  1) f1[k] = f2[k];
        }

        __syncthreads();
    }
}
