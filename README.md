# turbulentLBM

## Dependencies

```bash
sudo apt install build-essential cmake nvidia-cuda-toolkit libhdf5-dev g++-13
```

### HighFive

```bash
git clone https://github.com/highfive-devs/HighFive.git
cd HighFive
cmake -B build -DCMAKE_INSTALL_PREFIX=$HOME/.local \
      -DHIGHFIVE_USE_BOOST=OFF -DHIGHFIVE_UNIT_TESTS=OFF -DHIGHFIVE_EXAMPLES=OFF -DHIGHFIVE_BUILD_DOCS=OFF
cmake --install build
```

## Build

```bash
mkdir build && cd build
cmake ..
make
```
