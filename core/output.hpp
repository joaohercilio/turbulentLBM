#pragma once

#include <filesystem>
#include <string>
#include <vector>
#include <highfive/highfive.hpp>

#include "definitions.hpp"
#include "index.hpp"


static __global__ void velocityKernel(const dfloat* moments, float* velocity, const int NX, const int NY, const int NZ)
{
    const int x = blockIdx.x * BLOCK_SIZE_X + threadIdx.x;
    const int y = blockIdx.y * BLOCK_SIZE_Y + threadIdx.y;
    const int z = blockIdx.z * BLOCK_SIZE_Z + threadIdx.z;
    const size_t base = momIdxGlobal(0, x, y, z, NX, NY, NZ);
    const size_t idx = (static_cast<size_t>(z) * NY + y) * NX + x;
    const dfloat invRho = 1 / (RHO_0 + moments[base + DRHO * BLOCK_VOL]);

    velocity[3 * idx + 0] = moments[base + JX * BLOCK_VOL] * invRho;
    velocity[3 * idx + 1] = moments[base + JY * BLOCK_VOL] * invRho;
    velocity[3 * idx + 2] = moments[base + JZ * BLOCK_VOL] * invRho;
}


template <typename T>
inline HighFive::DataSet createAppendable(HighFive::Group& group, const std::string& name)
{
    HighFive::DataSetCreateProps props;
    props.add(HighFive::Chunking(std::vector<hsize_t>{100}));
    return group.createDataSet<T>(name, HighFive::DataSpace({0}, {HighFive::DataSpace::UNLIMITED}), props);
}

template <typename T>
inline void appendValue(HighFive::DataSet dataset, T value)
{
    const size_t n = dataset.getDimensions()[0];
    dataset.resize({n + 1});
    dataset.select({n}, {1}).write_raw(&value);
}


inline void createOutputFile(const size_t nx, const size_t ny, const size_t nz)
{
    std::filesystem::create_directories("lbm");
    HighFive::File file("lbm/output_7.vtkhdf", HighFive::File::Truncate);
    HighFive::Group root = file.createGroup("VTKHDF");

    root.createAttribute("Version", std::vector<long long>{2, 3});
    root.createAttribute("WholeExtent", std::vector<long long>{0, (long long)nx - 1, 0, (long long)ny - 1, 0, (long long)nz - 1});
    root.createAttribute("Origin", std::vector<double>{0, 0, 0});
    root.createAttribute("Spacing", std::vector<double>{1 , 1, 1});
    root.createAttribute("Direction", std::vector<double>{1, 0, 0, 0, 1, 0, 0, 0, 1});

    const char typeName[] = "ImageData";
    HighFive::FixedLengthStringType typeString(sizeof(typeName) - 1, HighFive::StringPadding::NullPadded);
    root.createAttribute("Type", HighFive::DataSpace::Scalar(), typeString).write_raw(typeName, typeString);

    HighFive::DataSetCreateProps velocityProps;
    velocityProps.add(HighFive::Chunking(std::vector<hsize_t>{1, 1, ny, nx, 3}));
    root.createGroup("PointData").createDataSet<float>("velocity",
        HighFive::DataSpace({0, nz, ny, nx, 3}, {HighFive::DataSpace::UNLIMITED, nz, ny, nx, 3}), velocityProps);

    HighFive::Group steps = root.createGroup("Steps");
    steps.createAttribute("NSteps", 0LL);
    createAppendable<double>(steps, "Values");
    HighFive::Group pointDataOffsets = steps.createGroup("PointDataOffsets");
    createAppendable<long long>(pointDataOffsets, "velocity");
}


inline void writeFields(const dfloat* moments, dfloat* scratch, double t, const int NX, const int NY, const int NZ)
{
    const size_t nx = NX, ny = NY, nz = NZ;
    const size_t nPoints = nx * ny * nz;

    float* deviceVelocity = reinterpret_cast<float*>(scratch);
    static std::vector<float> hostVelocity(3 * nPoints);
    velocityKernel<<<dim3(NX / BLOCK_SIZE_X, NY / BLOCK_SIZE_Y, NZ / BLOCK_SIZE_Z), dim3(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z)>>>(moments, deviceVelocity, NX, NY, NZ);
    cuda_CHECK(cudaGetLastError());
    cuda_CHECK(cudaMemcpy(hostVelocity.data(), deviceVelocity, 3 * nPoints * sizeof(float), cudaMemcpyDeviceToHost));

    HighFive::File file("lbm/output_7.vtkhdf", HighFive::File::ReadWrite);
    HighFive::Group root = file.getGroup("VTKHDF");
    HighFive::DataSet velocity = root.getDataSet("PointData/velocity");
    const size_t step = velocity.getDimensions()[0];

    velocity.resize({step + 1, nz, ny, nx, 3});
    velocity.select({step, 0, 0, 0, 0}, {1, nz, ny, nx, 3}).write_raw(hostVelocity.data());

    appendValue(root.getDataSet("Steps/Values"), t);
    appendValue(root.getDataSet("Steps/PointDataOffsets/velocity"), static_cast<long long>(step));
    root.getGroup("Steps").getAttribute("NSteps").write(static_cast<long long>(step + 1));
}
