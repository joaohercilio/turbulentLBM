#pragma once

#include "../core/definitions.hpp"

namespace d3q19_2nd {


constexpr int NUMBER_OF_VELOCITIES {19};

__device__ __constant__ constexpr int cx[19] = { 0,  1, -1,  0,  0,  0,  0,  1, -1,  1, -1,  1, -1,  1, -1,  0,  0,  0,  0 };
__device__ __constant__ constexpr int cy[19] = { 0,  0,  0,  1, -1,  0,  0,  1, -1, -1,  1,  0,  0,  0,  0, -1,  1, -1,  1 };
__device__ __constant__ constexpr int cz[19] = { 0,  0,  0,  0,  0,  1, -1,  0,  0,  0,  0,  1, -1, -1,  1, -1,  1,  1, -1 };


static __device__ __forceinline__ dfloat reconstructPopulation(
    int k, dfloat drho, dfloat jx, dfloat jy, dfloat jz,
    dfloat pxx, dfloat pxy, dfloat pxz,
    dfloat pyy, dfloat pyz, dfloat pzz)
{
    switch (k) {

        case 0:
            return (static_cast<dfloat>(1.0/3.0))*drho - static_cast<dfloat>(1.0/2.0)*pxx - static_cast<dfloat>(1.0/2.0)*pyy - static_cast<dfloat>(1.0/2.0)*pzz;
        case 1:
            return (static_cast<dfloat>(1.0/18.0))*drho + (static_cast<dfloat>(1.0/6.0))*jx + (static_cast<dfloat>(1.0/6.0))*pxx - static_cast<dfloat>(1.0/12.0)*pyy - static_cast<dfloat>(1.0/12.0)*pzz;
        case 2:
            return (static_cast<dfloat>(1.0/18.0))*drho - static_cast<dfloat>(1.0/6.0)*jx + (static_cast<dfloat>(1.0/6.0))*pxx - static_cast<dfloat>(1.0/12.0)*pyy - static_cast<dfloat>(1.0/12.0)*pzz;
        case 3:
            return (static_cast<dfloat>(1.0/18.0))*drho + (static_cast<dfloat>(1.0/6.0))*jy - static_cast<dfloat>(1.0/12.0)*pxx + (static_cast<dfloat>(1.0/6.0))*pyy - static_cast<dfloat>(1.0/12.0)*pzz;
        case 4:
            return (static_cast<dfloat>(1.0/18.0))*drho - static_cast<dfloat>(1.0/6.0)*jy - static_cast<dfloat>(1.0/12.0)*pxx + (static_cast<dfloat>(1.0/6.0))*pyy - static_cast<dfloat>(1.0/12.0)*pzz;
        case 5:
            return (static_cast<dfloat>(1.0/18.0))*drho + (static_cast<dfloat>(1.0/6.0))*jz - static_cast<dfloat>(1.0/12.0)*pxx - static_cast<dfloat>(1.0/12.0)*pyy + (static_cast<dfloat>(1.0/6.0))*pzz;
        case 6:
            return (static_cast<dfloat>(1.0/18.0))*drho - static_cast<dfloat>(1.0/6.0)*jz - static_cast<dfloat>(1.0/12.0)*pxx - static_cast<dfloat>(1.0/12.0)*pyy + (static_cast<dfloat>(1.0/6.0))*pzz;
        case 7:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx + (static_cast<dfloat>(1.0/12.0))*jy + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz;
        case 8:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx - static_cast<dfloat>(1.0/12.0)*jy + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz;
        case 9:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx - static_cast<dfloat>(1.0/12.0)*jy + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz;
        case 10:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx + (static_cast<dfloat>(1.0/12.0))*jy + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz;
        case 11:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx + (static_cast<dfloat>(1.0/12.0))*jz + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 12:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx - static_cast<dfloat>(1.0/12.0)*jz + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 13:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx - static_cast<dfloat>(1.0/12.0)*jz + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 14:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx + (static_cast<dfloat>(1.0/12.0))*jz + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 15:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jy - static_cast<dfloat>(1.0/12.0)*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy + (static_cast<dfloat>(1.0/4.0))*pyz + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 16:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jy + (static_cast<dfloat>(1.0/12.0))*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy + (static_cast<dfloat>(1.0/4.0))*pyz + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 17:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jy + (static_cast<dfloat>(1.0/12.0))*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/4.0)*pyz + (static_cast<dfloat>(1.0/12.0))*pzz;
        case 18:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jy - static_cast<dfloat>(1.0/12.0)*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/4.0)*pyz + (static_cast<dfloat>(1.0/12.0))*pzz;
    }
    return 0;
}

}


namespace d3q19_3rd {


constexpr int NUMBER_OF_VELOCITIES {19};

__device__ __constant__ constexpr int cx[19] = { 0,  1, -1,  0,  0,  0,  0,  1, -1,  1, -1,  1, -1,  1, -1,  0,  0,  0,  0 };
__device__ __constant__ constexpr int cy[19] = { 0,  0,  0,  1, -1,  0,  0,  1, -1, -1,  1,  0,  0,  0,  0, -1,  1, -1,  1 };
__device__ __constant__ constexpr int cz[19] = { 0,  0,  0,  0,  0,  1, -1,  0,  0,  0,  0,  1, -1, -1,  1, -1,  1,  1, -1 };


static __device__ __forceinline__ dfloat reconstructPopulation(
    int k, dfloat drho, dfloat jx, dfloat jy, dfloat jz,
    dfloat pxx, dfloat pxy, dfloat pxz,
    dfloat pyy, dfloat pyz, dfloat pzz)
{
    const dfloat rho = RHO_0 + drho;
    const dfloat ux = jx / rho, uy = jy / rho, uz = jz / rho;

    switch (k) {

        case 0:
            return (static_cast<dfloat>(1.0/3.0))*drho - static_cast<dfloat>(1.0/2.0)*pxx - static_cast<dfloat>(1.0/2.0)*pyy - static_cast<dfloat>(1.0/2.0)*pzz;
        case 1:
            return (static_cast<dfloat>(1.0/18.0))*drho + (static_cast<dfloat>(1.0/6.0))*jx + (static_cast<dfloat>(1.0/6.0))*pxx - static_cast<dfloat>(1.0/12.0)*pyy - static_cast<dfloat>(1.0/12.0)*pzz - uy*pxy - uz*pxz - static_cast<dfloat>(1.0/2.0)*ux*pyy - static_cast<dfloat>(1.0/2.0)*ux*pzz + rho*ux*uy*uy + rho*ux*uz*uz;
        case 2:
            return (static_cast<dfloat>(1.0/18.0))*drho - static_cast<dfloat>(1.0/6.0)*jx + (static_cast<dfloat>(1.0/6.0))*pxx - static_cast<dfloat>(1.0/12.0)*pyy - static_cast<dfloat>(1.0/12.0)*pzz + uy*pxy + uz*pxz + (static_cast<dfloat>(1.0/2.0))*ux*pyy + (static_cast<dfloat>(1.0/2.0))*ux*pzz - rho*ux*uy*uy - rho*ux*uz*uz;
        case 3:
            return (static_cast<dfloat>(1.0/18.0))*drho + (static_cast<dfloat>(1.0/6.0))*jy - static_cast<dfloat>(1.0/12.0)*pxx + (static_cast<dfloat>(1.0/6.0))*pyy - static_cast<dfloat>(1.0/12.0)*pzz - static_cast<dfloat>(1.0/2.0)*uy*pxx - ux*pxy - uz*pyz - static_cast<dfloat>(1.0/2.0)*uy*pzz + rho*ux*ux*uy + rho*uy*uz*uz;
        case 4:
            return (static_cast<dfloat>(1.0/18.0))*drho - static_cast<dfloat>(1.0/6.0)*jy - static_cast<dfloat>(1.0/12.0)*pxx + (static_cast<dfloat>(1.0/6.0))*pyy - static_cast<dfloat>(1.0/12.0)*pzz + (static_cast<dfloat>(1.0/2.0))*uy*pxx + ux*pxy + uz*pyz + (static_cast<dfloat>(1.0/2.0))*uy*pzz - rho*ux*ux*uy - rho*uy*uz*uz;
        case 5:
            return (static_cast<dfloat>(1.0/18.0))*drho + (static_cast<dfloat>(1.0/6.0))*jz - static_cast<dfloat>(1.0/12.0)*pxx - static_cast<dfloat>(1.0/12.0)*pyy + (static_cast<dfloat>(1.0/6.0))*pzz - static_cast<dfloat>(1.0/2.0)*uz*pxx - ux*pxz - static_cast<dfloat>(1.0/2.0)*uz*pyy - uy*pyz + rho*ux*ux*uz + rho*uy*uy*uz;
        case 6:
            return (static_cast<dfloat>(1.0/18.0))*drho - static_cast<dfloat>(1.0/6.0)*jz - static_cast<dfloat>(1.0/12.0)*pxx - static_cast<dfloat>(1.0/12.0)*pyy + (static_cast<dfloat>(1.0/6.0))*pzz + (static_cast<dfloat>(1.0/2.0))*uz*pxx + ux*pxz + (static_cast<dfloat>(1.0/2.0))*uz*pyy + uy*pyz - rho*ux*ux*uz - rho*uy*uy*uz;
        case 7:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx + (static_cast<dfloat>(1.0/12.0))*jy + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz + (static_cast<dfloat>(1.0/4.0))*uy*pxx + (static_cast<dfloat>(1.0/2.0))*ux*pxy + (static_cast<dfloat>(1.0/2.0))*uy*pxy + (static_cast<dfloat>(1.0/4.0))*ux*pyy - static_cast<dfloat>(1.0/2.0)*rho*ux*ux*uy - static_cast<dfloat>(1.0/2.0)*rho*ux*uy*uy;
        case 8:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx - static_cast<dfloat>(1.0/12.0)*jy + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz - static_cast<dfloat>(1.0/4.0)*uy*pxx - static_cast<dfloat>(1.0/2.0)*ux*pxy - static_cast<dfloat>(1.0/2.0)*uy*pxy - static_cast<dfloat>(1.0/4.0)*ux*pyy + (static_cast<dfloat>(1.0/2.0))*rho*ux*ux*uy + (static_cast<dfloat>(1.0/2.0))*rho*ux*uy*uy;
        case 9:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx - static_cast<dfloat>(1.0/12.0)*jy + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz - static_cast<dfloat>(1.0/4.0)*uy*pxx - static_cast<dfloat>(1.0/2.0)*ux*pxy + (static_cast<dfloat>(1.0/2.0))*uy*pxy + (static_cast<dfloat>(1.0/4.0))*ux*pyy + (static_cast<dfloat>(1.0/2.0))*rho*ux*ux*uy - static_cast<dfloat>(1.0/2.0)*rho*ux*uy*uy;
        case 10:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx + (static_cast<dfloat>(1.0/12.0))*jy + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxy + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/24.0)*pzz + (static_cast<dfloat>(1.0/4.0))*uy*pxx + (static_cast<dfloat>(1.0/2.0))*ux*pxy - static_cast<dfloat>(1.0/2.0)*uy*pxy - static_cast<dfloat>(1.0/4.0)*ux*pyy - static_cast<dfloat>(1.0/2.0)*rho*ux*ux*uy + (static_cast<dfloat>(1.0/2.0))*rho*ux*uy*uy;
        case 11:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx + (static_cast<dfloat>(1.0/12.0))*jz + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz + (static_cast<dfloat>(1.0/4.0))*uz*pxx + (static_cast<dfloat>(1.0/2.0))*ux*pxz + (static_cast<dfloat>(1.0/2.0))*uz*pxz + (static_cast<dfloat>(1.0/4.0))*ux*pzz - static_cast<dfloat>(1.0/2.0)*rho*ux*ux*uz - static_cast<dfloat>(1.0/2.0)*rho*ux*uz*uz;
        case 12:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx - static_cast<dfloat>(1.0/12.0)*jz + (static_cast<dfloat>(1.0/12.0))*pxx + (static_cast<dfloat>(1.0/4.0))*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz - static_cast<dfloat>(1.0/4.0)*uz*pxx - static_cast<dfloat>(1.0/2.0)*ux*pxz - static_cast<dfloat>(1.0/2.0)*uz*pxz - static_cast<dfloat>(1.0/4.0)*ux*pzz + (static_cast<dfloat>(1.0/2.0))*rho*ux*ux*uz + (static_cast<dfloat>(1.0/2.0))*rho*ux*uz*uz;
        case 13:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jx - static_cast<dfloat>(1.0/12.0)*jz + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz - static_cast<dfloat>(1.0/4.0)*uz*pxx - static_cast<dfloat>(1.0/2.0)*ux*pxz + (static_cast<dfloat>(1.0/2.0))*uz*pxz + (static_cast<dfloat>(1.0/4.0))*ux*pzz + (static_cast<dfloat>(1.0/2.0))*rho*ux*ux*uz - static_cast<dfloat>(1.0/2.0)*rho*ux*uz*uz;
        case 14:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jx + (static_cast<dfloat>(1.0/12.0))*jz + (static_cast<dfloat>(1.0/12.0))*pxx - static_cast<dfloat>(1.0/4.0)*pxz - static_cast<dfloat>(1.0/24.0)*pyy + (static_cast<dfloat>(1.0/12.0))*pzz + (static_cast<dfloat>(1.0/4.0))*uz*pxx + (static_cast<dfloat>(1.0/2.0))*ux*pxz - static_cast<dfloat>(1.0/2.0)*uz*pxz - static_cast<dfloat>(1.0/4.0)*ux*pzz - static_cast<dfloat>(1.0/2.0)*rho*ux*ux*uz + (static_cast<dfloat>(1.0/2.0))*rho*ux*uz*uz;
        case 15:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jy - static_cast<dfloat>(1.0/12.0)*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy + (static_cast<dfloat>(1.0/4.0))*pyz + (static_cast<dfloat>(1.0/12.0))*pzz - static_cast<dfloat>(1.0/4.0)*uz*pyy - static_cast<dfloat>(1.0/2.0)*uy*pyz - static_cast<dfloat>(1.0/2.0)*uz*pyz - static_cast<dfloat>(1.0/4.0)*uy*pzz + (static_cast<dfloat>(1.0/2.0))*rho*uy*uy*uz + (static_cast<dfloat>(1.0/2.0))*rho*uy*uz*uz;
        case 16:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jy + (static_cast<dfloat>(1.0/12.0))*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy + (static_cast<dfloat>(1.0/4.0))*pyz + (static_cast<dfloat>(1.0/12.0))*pzz + (static_cast<dfloat>(1.0/4.0))*uz*pyy + (static_cast<dfloat>(1.0/2.0))*uy*pyz + (static_cast<dfloat>(1.0/2.0))*uz*pyz + (static_cast<dfloat>(1.0/4.0))*uy*pzz - static_cast<dfloat>(1.0/2.0)*rho*uy*uy*uz - static_cast<dfloat>(1.0/2.0)*rho*uy*uz*uz;
        case 17:
            return (static_cast<dfloat>(1.0/36.0))*drho - static_cast<dfloat>(1.0/12.0)*jy + (static_cast<dfloat>(1.0/12.0))*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/4.0)*pyz + (static_cast<dfloat>(1.0/12.0))*pzz + (static_cast<dfloat>(1.0/4.0))*uz*pyy + (static_cast<dfloat>(1.0/2.0))*uy*pyz - static_cast<dfloat>(1.0/2.0)*uz*pyz - static_cast<dfloat>(1.0/4.0)*uy*pzz - static_cast<dfloat>(1.0/2.0)*rho*uy*uy*uz + (static_cast<dfloat>(1.0/2.0))*rho*uy*uz*uz;
        case 18:
            return (static_cast<dfloat>(1.0/36.0))*drho + (static_cast<dfloat>(1.0/12.0))*jy - static_cast<dfloat>(1.0/12.0)*jz - static_cast<dfloat>(1.0/24.0)*pxx + (static_cast<dfloat>(1.0/12.0))*pyy - static_cast<dfloat>(1.0/4.0)*pyz + (static_cast<dfloat>(1.0/12.0))*pzz - static_cast<dfloat>(1.0/4.0)*uz*pyy - static_cast<dfloat>(1.0/2.0)*uy*pyz + (static_cast<dfloat>(1.0/2.0))*uz*pyz + (static_cast<dfloat>(1.0/4.0))*uy*pzz + (static_cast<dfloat>(1.0/2.0))*rho*uy*uy*uz - static_cast<dfloat>(1.0/2.0)*rho*uy*uz*uz;
    }
    return 0;
}

}
