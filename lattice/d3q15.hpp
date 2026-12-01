#pragma once

#include "../core/definitions.hpp"

namespace d3q15_2nd {


constexpr int NUMBER_OF_VELOCITIES {15};

__device__ __constant__ constexpr int cx[15] = {  0,  1, -1,  0,  0,  0,  0,  1, -1,  1, -1,  1, -1, -1,  1 };
__device__ __constant__ constexpr int cy[15] = {  0,  0,  0,  1, -1,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1 };
__device__ __constant__ constexpr int cz[15] = {  0,  0,  0,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1 };


static __device__ __forceinline__ dfloat reconstructPopulation(
    int k, dfloat drho, dfloat jx, dfloat jy, dfloat jz,
    dfloat pxx, dfloat pxy, dfloat pxz,
    dfloat pyy, dfloat pyz, dfloat pzz)
{
    switch (k) {

        case 0:
            return (static_cast<dfloat>(2.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*pxx - static_cast<dfloat>(1.0/3.0)*pyy - static_cast<dfloat>(1.0/3.0)*pzz;
        case 1:
            return (static_cast<dfloat>(1.0/9.0))*drho + (static_cast<dfloat>(1.0/3.0))*jx + (static_cast<dfloat>(1.0/3.0))*pxx - static_cast<dfloat>(1.0/6.0)*pyy - static_cast<dfloat>(1.0/6.0)*pzz;
        case 2:
            return (static_cast<dfloat>(1.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*jx + (static_cast<dfloat>(1.0/3.0))*pxx - static_cast<dfloat>(1.0/6.0)*pyy - static_cast<dfloat>(1.0/6.0)*pzz;
        case 3:
            return (static_cast<dfloat>(1.0/9.0))*drho + (static_cast<dfloat>(1.0/3.0))*jy - static_cast<dfloat>(1.0/6.0)*pxx + (static_cast<dfloat>(1.0/3.0))*pyy - static_cast<dfloat>(1.0/6.0)*pzz;
        case 4:
            return (static_cast<dfloat>(1.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*jy - static_cast<dfloat>(1.0/6.0)*pxx + (static_cast<dfloat>(1.0/3.0))*pyy - static_cast<dfloat>(1.0/6.0)*pzz;
        case 5:
            return (static_cast<dfloat>(1.0/9.0))*drho + (static_cast<dfloat>(1.0/3.0))*jz - static_cast<dfloat>(1.0/6.0)*pxx - static_cast<dfloat>(1.0/6.0)*pyy + (static_cast<dfloat>(1.0/3.0))*pzz;
        case 6:
            return (static_cast<dfloat>(1.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*jz - static_cast<dfloat>(1.0/6.0)*pxx - static_cast<dfloat>(1.0/6.0)*pyy + (static_cast<dfloat>(1.0/3.0))*pzz;
        case 7:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx + (static_cast<dfloat>(1.0/24.0))*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 8:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx - static_cast<dfloat>(1.0/24.0)*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 9:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx + (static_cast<dfloat>(1.0/24.0))*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 10:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx - static_cast<dfloat>(1.0/24.0)*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 11:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx - static_cast<dfloat>(1.0/24.0)*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 12:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx + (static_cast<dfloat>(1.0/24.0))*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 13:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx + (static_cast<dfloat>(1.0/24.0))*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
        case 14:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx - static_cast<dfloat>(1.0/24.0)*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz;
    }
    return 0;
}

}


namespace d3q15_3rd {


constexpr int NUMBER_OF_VELOCITIES {15};

__device__ __constant__ constexpr int cx[15] = {  0,  1, -1,  0,  0,  0,  0,  1, -1,  1, -1,  1, -1, -1,  1 };
__device__ __constant__ constexpr int cy[15] = {  0,  0,  0,  1, -1,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1 };
__device__ __constant__ constexpr int cz[15] = {  0,  0,  0,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1 };


static __device__ __forceinline__ dfloat reconstructPopulation(
    int k, dfloat drho, dfloat jx, dfloat jy, dfloat jz,
    dfloat pxx, dfloat pxy, dfloat pxz,
    dfloat pyy, dfloat pyz, dfloat pzz)
{
    const dfloat rho = RHO_0 + drho;
    const dfloat ux = jx / rho, uy = jy / rho, uz = jz / rho;

    switch (k) {

        case 0:
            return (static_cast<dfloat>(2.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*pxx - static_cast<dfloat>(1.0/3.0)*pyy - static_cast<dfloat>(1.0/3.0)*pzz;
        case 1:
            return (static_cast<dfloat>(1.0/9.0))*drho + (static_cast<dfloat>(1.0/3.0))*jx + (static_cast<dfloat>(1.0/3.0))*pxx - static_cast<dfloat>(1.0/6.0)*pyy - static_cast<dfloat>(1.0/6.0)*pzz - static_cast<dfloat>(1.0/2.0)*uy*pxy - static_cast<dfloat>(1.0/2.0)*uz*pxz - static_cast<dfloat>(1.0/4.0)*ux*pyy - static_cast<dfloat>(1.0/4.0)*ux*pzz + (static_cast<dfloat>(1.0/2.0))*rho*ux*uy*uy + (static_cast<dfloat>(1.0/2.0))*rho*ux*uz*uz;
        case 2:
            return (static_cast<dfloat>(1.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*jx + (static_cast<dfloat>(1.0/3.0))*pxx - static_cast<dfloat>(1.0/6.0)*pyy - static_cast<dfloat>(1.0/6.0)*pzz + (static_cast<dfloat>(1.0/2.0))*uy*pxy + (static_cast<dfloat>(1.0/2.0))*uz*pxz + (static_cast<dfloat>(1.0/4.0))*ux*pyy + (static_cast<dfloat>(1.0/4.0))*ux*pzz - static_cast<dfloat>(1.0/2.0)*rho*ux*uy*uy - static_cast<dfloat>(1.0/2.0)*rho*ux*uz*uz;
        case 3:
            return (static_cast<dfloat>(1.0/9.0))*drho + (static_cast<dfloat>(1.0/3.0))*jy - static_cast<dfloat>(1.0/6.0)*pxx + (static_cast<dfloat>(1.0/3.0))*pyy - static_cast<dfloat>(1.0/6.0)*pzz - static_cast<dfloat>(1.0/4.0)*uy*pxx - static_cast<dfloat>(1.0/2.0)*ux*pxy - static_cast<dfloat>(1.0/2.0)*uz*pyz - static_cast<dfloat>(1.0/4.0)*uy*pzz + (static_cast<dfloat>(1.0/2.0))*rho*ux*ux*uy + (static_cast<dfloat>(1.0/2.0))*rho*uy*uz*uz;
        case 4:
            return (static_cast<dfloat>(1.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*jy - static_cast<dfloat>(1.0/6.0)*pxx + (static_cast<dfloat>(1.0/3.0))*pyy - static_cast<dfloat>(1.0/6.0)*pzz + (static_cast<dfloat>(1.0/4.0))*uy*pxx + (static_cast<dfloat>(1.0/2.0))*ux*pxy + (static_cast<dfloat>(1.0/2.0))*uz*pyz + (static_cast<dfloat>(1.0/4.0))*uy*pzz - static_cast<dfloat>(1.0/2.0)*rho*ux*ux*uy - static_cast<dfloat>(1.0/2.0)*rho*uy*uz*uz;
        case 5:
            return (static_cast<dfloat>(1.0/9.0))*drho + (static_cast<dfloat>(1.0/3.0))*jz - static_cast<dfloat>(1.0/6.0)*pxx - static_cast<dfloat>(1.0/6.0)*pyy + (static_cast<dfloat>(1.0/3.0))*pzz - static_cast<dfloat>(1.0/4.0)*uz*pxx - static_cast<dfloat>(1.0/2.0)*ux*pxz - static_cast<dfloat>(1.0/4.0)*uz*pyy - static_cast<dfloat>(1.0/2.0)*uy*pyz + (static_cast<dfloat>(1.0/2.0))*rho*ux*ux*uz + (static_cast<dfloat>(1.0/2.0))*rho*uy*uy*uz;
        case 6:
            return (static_cast<dfloat>(1.0/9.0))*drho - static_cast<dfloat>(1.0/3.0)*jz - static_cast<dfloat>(1.0/6.0)*pxx - static_cast<dfloat>(1.0/6.0)*pyy + (static_cast<dfloat>(1.0/3.0))*pzz + (static_cast<dfloat>(1.0/4.0))*uz*pxx + (static_cast<dfloat>(1.0/2.0))*ux*pxz + (static_cast<dfloat>(1.0/4.0))*uz*pyy + (static_cast<dfloat>(1.0/2.0))*uy*pyz - static_cast<dfloat>(1.0/2.0)*rho*ux*ux*uz - static_cast<dfloat>(1.0/2.0)*rho*uy*uy*uz;
        case 7:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx + (static_cast<dfloat>(1.0/24.0))*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pxx + (static_cast<dfloat>(1.0/16.0))*uz*pxx + (static_cast<dfloat>(1.0/8.0))*ux*pxy + (static_cast<dfloat>(1.0/8.0))*uy*pxy + (static_cast<dfloat>(1.0/8.0))*uz*pxy + (static_cast<dfloat>(1.0/8.0))*ux*pxz + (static_cast<dfloat>(1.0/8.0))*uy*pxz + (static_cast<dfloat>(1.0/8.0))*uz*pxz + (static_cast<dfloat>(1.0/16.0))*ux*pyy + (static_cast<dfloat>(1.0/16.0))*uz*pyy + (static_cast<dfloat>(1.0/8.0))*ux*pyz + (static_cast<dfloat>(1.0/8.0))*uy*pyz + (static_cast<dfloat>(1.0/8.0))*uz*pyz + (static_cast<dfloat>(1.0/16.0))*ux*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pzz - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uy - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uy*uy - static_cast<dfloat>(1.0/4.0)*rho*ux*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uz*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uz*uz;
        case 8:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx - static_cast<dfloat>(1.0/24.0)*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz - static_cast<dfloat>(1.0/16.0)*uy*pxx - static_cast<dfloat>(1.0/16.0)*uz*pxx - static_cast<dfloat>(1.0/8.0)*ux*pxy - static_cast<dfloat>(1.0/8.0)*uy*pxy - static_cast<dfloat>(1.0/8.0)*uz*pxy - static_cast<dfloat>(1.0/8.0)*ux*pxz - static_cast<dfloat>(1.0/8.0)*uy*pxz - static_cast<dfloat>(1.0/8.0)*uz*pxz - static_cast<dfloat>(1.0/16.0)*ux*pyy - static_cast<dfloat>(1.0/16.0)*uz*pyy - static_cast<dfloat>(1.0/8.0)*ux*pyz - static_cast<dfloat>(1.0/8.0)*uy*pyz - static_cast<dfloat>(1.0/8.0)*uz*pyz - static_cast<dfloat>(1.0/16.0)*ux*pzz - static_cast<dfloat>(1.0/16.0)*uy*pzz + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uy + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uy*uy + (static_cast<dfloat>(1.0/4.0))*rho*ux*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uz*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uz*uz;
        case 9:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx + (static_cast<dfloat>(1.0/24.0))*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pxx - static_cast<dfloat>(1.0/16.0)*uz*pxx + (static_cast<dfloat>(1.0/8.0))*ux*pxy + (static_cast<dfloat>(1.0/8.0))*uy*pxy - static_cast<dfloat>(1.0/8.0)*uz*pxy - static_cast<dfloat>(1.0/8.0)*ux*pxz - static_cast<dfloat>(1.0/8.0)*uy*pxz + (static_cast<dfloat>(1.0/8.0))*uz*pxz + (static_cast<dfloat>(1.0/16.0))*ux*pyy - static_cast<dfloat>(1.0/16.0)*uz*pyy - static_cast<dfloat>(1.0/8.0)*ux*pyz - static_cast<dfloat>(1.0/8.0)*uy*pyz + (static_cast<dfloat>(1.0/8.0))*uz*pyz + (static_cast<dfloat>(1.0/16.0))*ux*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pzz - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uy + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uy*uy + (static_cast<dfloat>(1.0/4.0))*rho*ux*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uz*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uz*uz;
        case 10:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx - static_cast<dfloat>(1.0/24.0)*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx + (static_cast<dfloat>(1.0/8.0))*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz - static_cast<dfloat>(1.0/16.0)*uy*pxx + (static_cast<dfloat>(1.0/16.0))*uz*pxx - static_cast<dfloat>(1.0/8.0)*ux*pxy - static_cast<dfloat>(1.0/8.0)*uy*pxy + (static_cast<dfloat>(1.0/8.0))*uz*pxy + (static_cast<dfloat>(1.0/8.0))*ux*pxz + (static_cast<dfloat>(1.0/8.0))*uy*pxz - static_cast<dfloat>(1.0/8.0)*uz*pxz - static_cast<dfloat>(1.0/16.0)*ux*pyy + (static_cast<dfloat>(1.0/16.0))*uz*pyy + (static_cast<dfloat>(1.0/8.0))*ux*pyz + (static_cast<dfloat>(1.0/8.0))*uy*pyz - static_cast<dfloat>(1.0/8.0)*uz*pyz - static_cast<dfloat>(1.0/16.0)*ux*pzz - static_cast<dfloat>(1.0/16.0)*uy*pzz + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uy - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uy*uy - static_cast<dfloat>(1.0/4.0)*rho*ux*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uz*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uz*uz;
        case 11:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx - static_cast<dfloat>(1.0/24.0)*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz - static_cast<dfloat>(1.0/16.0)*uy*pxx + (static_cast<dfloat>(1.0/16.0))*uz*pxx - static_cast<dfloat>(1.0/8.0)*ux*pxy + (static_cast<dfloat>(1.0/8.0))*uy*pxy - static_cast<dfloat>(1.0/8.0)*uz*pxy + (static_cast<dfloat>(1.0/8.0))*ux*pxz - static_cast<dfloat>(1.0/8.0)*uy*pxz + (static_cast<dfloat>(1.0/8.0))*uz*pxz + (static_cast<dfloat>(1.0/16.0))*ux*pyy + (static_cast<dfloat>(1.0/16.0))*uz*pyy - static_cast<dfloat>(1.0/8.0)*ux*pyz + (static_cast<dfloat>(1.0/8.0))*uy*pyz - static_cast<dfloat>(1.0/8.0)*uz*pyz + (static_cast<dfloat>(1.0/16.0))*ux*pzz - static_cast<dfloat>(1.0/16.0)*uy*pzz + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uy - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uy*uy + (static_cast<dfloat>(1.0/4.0))*rho*ux*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uz*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uz*uz;
        case 12:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx + (static_cast<dfloat>(1.0/24.0))*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy + (static_cast<dfloat>(1.0/8.0))*pxz + (static_cast<dfloat>(1.0/24.0))*pyy - static_cast<dfloat>(1.0/8.0)*pyz + (static_cast<dfloat>(1.0/24.0))*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pxx - static_cast<dfloat>(1.0/16.0)*uz*pxx + (static_cast<dfloat>(1.0/8.0))*ux*pxy - static_cast<dfloat>(1.0/8.0)*uy*pxy + (static_cast<dfloat>(1.0/8.0))*uz*pxy - static_cast<dfloat>(1.0/8.0)*ux*pxz + (static_cast<dfloat>(1.0/8.0))*uy*pxz - static_cast<dfloat>(1.0/8.0)*uz*pxz - static_cast<dfloat>(1.0/16.0)*ux*pyy - static_cast<dfloat>(1.0/16.0)*uz*pyy + (static_cast<dfloat>(1.0/8.0))*ux*pyz - static_cast<dfloat>(1.0/8.0)*uy*pyz + (static_cast<dfloat>(1.0/8.0))*uz*pyz - static_cast<dfloat>(1.0/16.0)*ux*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pzz - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uy + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uy*uy - static_cast<dfloat>(1.0/4.0)*rho*ux*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uz*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uz*uz;
        case 13:
            return (static_cast<dfloat>(1.0/72.0))*drho - static_cast<dfloat>(1.0/24.0)*jx + (static_cast<dfloat>(1.0/24.0))*jy + (static_cast<dfloat>(1.0/24.0))*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pxx + (static_cast<dfloat>(1.0/16.0))*uz*pxx + (static_cast<dfloat>(1.0/8.0))*ux*pxy - static_cast<dfloat>(1.0/8.0)*uy*pxy - static_cast<dfloat>(1.0/8.0)*uz*pxy + (static_cast<dfloat>(1.0/8.0))*ux*pxz - static_cast<dfloat>(1.0/8.0)*uy*pxz - static_cast<dfloat>(1.0/8.0)*uz*pxz - static_cast<dfloat>(1.0/16.0)*ux*pyy + (static_cast<dfloat>(1.0/16.0))*uz*pyy - static_cast<dfloat>(1.0/8.0)*ux*pyz + (static_cast<dfloat>(1.0/8.0))*uy*pyz + (static_cast<dfloat>(1.0/8.0))*uz*pyz - static_cast<dfloat>(1.0/16.0)*ux*pzz + (static_cast<dfloat>(1.0/16.0))*uy*pzz - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uy - static_cast<dfloat>(1.0/8.0)*rho*ux*ux*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uy*uy + (static_cast<dfloat>(1.0/4.0))*rho*ux*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*ux*uz*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*uy*uz*uz;
        case 14:
            return (static_cast<dfloat>(1.0/72.0))*drho + (static_cast<dfloat>(1.0/24.0))*jx - static_cast<dfloat>(1.0/24.0)*jy - static_cast<dfloat>(1.0/24.0)*jz + (static_cast<dfloat>(1.0/24.0))*pxx - static_cast<dfloat>(1.0/8.0)*pxy - static_cast<dfloat>(1.0/8.0)*pxz + (static_cast<dfloat>(1.0/24.0))*pyy + (static_cast<dfloat>(1.0/8.0))*pyz + (static_cast<dfloat>(1.0/24.0))*pzz - static_cast<dfloat>(1.0/16.0)*uy*pxx - static_cast<dfloat>(1.0/16.0)*uz*pxx - static_cast<dfloat>(1.0/8.0)*ux*pxy + (static_cast<dfloat>(1.0/8.0))*uy*pxy + (static_cast<dfloat>(1.0/8.0))*uz*pxy - static_cast<dfloat>(1.0/8.0)*ux*pxz + (static_cast<dfloat>(1.0/8.0))*uy*pxz + (static_cast<dfloat>(1.0/8.0))*uz*pxz + (static_cast<dfloat>(1.0/16.0))*ux*pyy - static_cast<dfloat>(1.0/16.0)*uz*pyy + (static_cast<dfloat>(1.0/8.0))*ux*pyz - static_cast<dfloat>(1.0/8.0)*uy*pyz - static_cast<dfloat>(1.0/8.0)*uz*pyz + (static_cast<dfloat>(1.0/16.0))*ux*pzz - static_cast<dfloat>(1.0/16.0)*uy*pzz + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uy + (static_cast<dfloat>(1.0/8.0))*rho*ux*ux*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uy*uy - static_cast<dfloat>(1.0/4.0)*rho*ux*uy*uz - static_cast<dfloat>(1.0/8.0)*rho*ux*uz*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uy*uz + (static_cast<dfloat>(1.0/8.0))*rho*uy*uz*uz;
    }
    return 0;
}

}
