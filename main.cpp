#include <iostream>
#include <iomanip>
#include <chrono>

#include "core/definitions.hpp"
#include "core/lbm.hpp"

#include "problems/homogeneousTurbulence.hpp"

void reportDevice(int deviceId)
{
    cudaDeviceProp prop;
    cuda_CHECK(cudaGetDeviceProperties(&prop, deviceId));

    std::string archName {"sm_" + std::to_string(prop.major) + std::to_string(prop.minor)};

    std::cout << "Device " << deviceId
            << " | " << std::setw(20) << std::left << prop.name
            << " | " << std::setw(8) << std::left << archName
            << " | " << std::setw(6) << std::right
            << prop.totalGlobalMem / (1024 * 1024) << " MB\n";
}

const dfloat OMEGA_EQ {1 / TAU};
const dfloat OMEGA_NEQ {1 - OMEGA_EQ};


static_assert(NX % BLOCK_SIZE_X == 0);
static_assert(NY % BLOCK_SIZE_Y == 0);
static_assert(NZ % BLOCK_SIZE_Z == 0);
static_assert(BLOCK_VOL <= 1024);


int main()
{
    int deviceId = 1;
    
    cuda_CHECK(cudaSetDevice(deviceId));
    reportDevice(deviceId);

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

    output(momentsA, momentsB, 0);   

    const auto t0 = std::chrono::steady_clock::now();
    auto tLast = t0;

    constexpr double reportSeconds = 0.5;   // progress line refresh (wall time)
    int tLastReport = 0;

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

        cuda_CHECK(cudaDeviceSynchronize());   
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - tLast).count() >= reportSeconds)
        {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t0).count();
            const double intervalTime = std::chrono::duration<double>(now - tLast).count();
            const double mlups = static_cast<double>(numberOfNodes) * (t - tLastReport) / (intervalTime * 1.0e6);
            const double eta = elapsed * (N_STEPS - t) / t;
            tLast = now;
            tLastReport = t;

            auto hoursMinutes = [](double seconds) {
                const int s = static_cast<int>(seconds);
                const int minutes = s % 3600 / 60;
                return std::to_string(s / 3600) + "h" + (minutes < 10 ? "0" : "") + std::to_string(minutes) + "min";
            };

            std::cout << '\r' << std::fixed << std::setprecision(1)
                      << "Step: " << t << '\t' << 100.0 * t / N_STEPS << "%"
                      << "\tElapsed: " << hoursMinutes(elapsed)
                      << "\tETA: " << hoursMinutes(eta)
                      << "\tMLUPS: " << mlups << "   "
                      << std::defaultfloat << std::flush;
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
