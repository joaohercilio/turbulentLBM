#include <iostream>
#include <iomanip>
#include <chrono>

#include "core/definitions.hpp"
#include "core/lbm.hpp"

#include "problems/homogeneousTurbulence.hpp"

// void reportDevices()
// {
//     int deviceCount {0};
//     cuda_CHECK(cudaGetDeviceCount(&deviceCount));

//     for (int id = 0; id < deviceCount; ++id)
//     {
//         cudaDeviceProp_t prop;
//         cuda_CHECK(cudaGetDeviceProperties(&prop, id));

//         #if defined(__cuda_PLATFORM_AMD__)
//             std::string archName {prop.gcnArchName};
//         #else
//             std::string archName {"sm_" + std::to_string(prop.major) + std::to_string(prop.minor)};
//         #endif

//         std::cout << "Device " << id
//                 << " | " << std::setw(20) << std::left << prop.name
//                 << " | " << std::setw(8) << std::left << archName
//                 << " | " << std::setw(6) << std::right
//                 << prop.totalGlobalMem / (1024 * 1024) << " MB\n";
//     }
// }

const dfloat OMEGA_EQ {1 / TAU};
const dfloat OMEGA_NEQ {1 - OMEGA_EQ};


static_assert(NX % BLOCK_SIZE_X == 0);
static_assert(NY % BLOCK_SIZE_Y == 0);
static_assert(NZ % BLOCK_SIZE_Z == 0);
static_assert(BLOCK_VOL <= 1024);


int main()
{
    cuda_CHECK(cudaSetDevice(1));

    constexpr size_t numberOfNodes = static_cast<size_t>(NX) * NY * NZ;
    constexpr size_t numberOfElements = numberOfNodes * NUMBER_OF_MOMENTS;

    dim3 block {BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z};
    dim3 grid {NX / BLOCK_SIZE_X, NY / BLOCK_SIZE_Y, NZ / BLOCK_SIZE_Z};

    dfloat* momentsA = nullptr;
    dfloat* momentsB = nullptr;

    cuda_CHECK(cudaMalloc(&momentsA, numberOfElements * sizeof(dfloat)));
    cuda_CHECK(cudaMalloc(&momentsB, numberOfElements * sizeof(dfloat)));

    cuda_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, KERNEL_SMEM));

    initialize(momentsA, momentsB, grid, block);

    cuda_CHECK(cudaGetLastError());
    cuda_CHECK(cudaDeviceSynchronize());

    const auto t0 = std::chrono::steady_clock::now();
    auto tLast = t0;

    int reportInterval = N_STEPS / 100 ;

    double nextOut = DT_OUT;

    for (int t = 1; t <= N_STEPS+1; ++t)
    {
        kernel<<<dim3(grid.x, grid.y, (NZ + Z_CHUNK - 1) / Z_CHUNK), block, KERNEL_SMEM>>>(momentsA, momentsB, NX, NY, NZ, OMEGA_EQ, OMEGA_NEQ);
        cuda_CHECK(cudaGetLastError());
        std::swap(momentsA, momentsB);
        boundary(momentsA);

        if (t == std::lround(nextOut))
        {
            output(momentsA, momentsB, t);
            nextOut += DT_OUT;
        }

        if (t > 0 && t % reportInterval == 0)
        {
            cuda_CHECK(cudaDeviceSynchronize());

            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t0).count();
            const double intervalTime = std::chrono::duration<double>(now - tLast).count();
            const double mlups = static_cast<double>(numberOfNodes) * reportInterval / (intervalTime * 1.0e6);
            const double eta = elapsed * (N_STEPS - t) / t;
            tLast = now;

            auto hoursMinutes = [](double seconds) {
                const int s = static_cast<int>(seconds);
                const int minutes = s % 3600 / 60;
                return std::to_string(s / 3600) + "h" + (minutes < 10 ? "0" : "") + std::to_string(minutes) + "min";
            };

            std::cout << std::fixed << std::setprecision(1)
                      << "Step: " << t << '\t' << 100.0 * t / N_STEPS << "%"
                      << "\tElapsed: " << hoursMinutes(elapsed)
                      << "\tETA: " << hoursMinutes(eta)
                      << "\tMLUPS: " << mlups
                      << std::defaultfloat << std::endl;
        }
    }

    cuda_CHECK(cudaDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\nMLUPS: " << std::fixed << std::setprecision(1) << static_cast<double>(numberOfNodes) * N_STEPS / (sec * 1.0e6) << '\n';

    cuda_CHECK(cudaFree(momentsA));
    cuda_CHECK(cudaFree(momentsB));

    return 0;
}
