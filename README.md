# Heterogeneous CPU+GPU Unstructured Finite Volume Poisson Solver

A scalable C++/CUDA cell-centered Finite Volume Method (FVM) solver for the steady Poisson equation

$$-\nabla \cdot (\kappa \nabla \phi) = f$$

on arbitrary 2D and 3D unstructured meshes, partitioning cells across CPU (OpenMP) and GPU (CUDA) subdomains with asynchronous halo communication overlapping.

## Architecture

- **Unstructured Mesh & Geometry (`include/poisson/mesh.hpp`, `src/mesh.cpp`)**: Supports 2D polygons/triangles/quads and 3D tetrahedra/hexahedra/polyhedra with Gauss-divergence volume and centroid computation, face orientation enforcement, and Gmsh v2.2 ASCII import + legacy VTK export (`src/mesh_generator.cpp`).
- **Graph & Geometric Partitioning (`src/partitioner.cpp`)**: Splits cells according to `--gpu-fraction` using either BFS connectivity growth (to minimize cut faces) or Recursive Coordinate Bisection (`RCB`). Locally reorders each subdomain so interior cells precede cut-interface cells, enabling overlapped compute and communication.
- **Non-Orthogonal FVM Discretizer (`src/fvm_discretizer.cpp`)**: Discretizes diffusive fluxes using harmonic face diffusivity and over-relaxed orthogonal/skewness decomposition ($\mathbf{S}_f = \mathbf{E}_f + \mathbf{T}_f$) with Green-Gauss cell gradients and deferred correction for skewed meshes. Supports Dirichlet, Neumann, and Robin boundary conditions.
- **Heterogeneous PCG Solver (`src/hetero_solver.cpp`)**: Coupled Jacobi-preconditioned Conjugate Gradient solver running CPU OpenMP kernels concurrently with GPU CUDA kernels (`src/gpu/gpu_backend.cu`). Uses dual non-blocking CUDA streams (`stream_compute`, `stream_comm`) and pinned host staging buffers (`cudaMallocHost`) so GPU interior SpMV overlaps with D2H/H2D halo transfers.
- **Portable Build Fallback (`src/cpu/gpu_backend_cpu_fallback.cpp`)**: When `nvcc` is not installed (`POISSON_CUDA_MODE=AUTO` or `OFF`), CMake automatically compiles an OpenMP CPU-emulation backend for the GPU subdomain while keeping all `.cu` CUDA kernels intact.

## Building

### CPU + OpenMP Fallback (MinGW + Ninja)

```bash
cmake -S . -B build/cpu-mingw -G Ninja -DCMAKE_BUILD_TYPE=Release -DPOISSON_CUDA_MODE=OFF
cmake --build build/cpu-mingw
```

### Full Heterogeneous CPU + CUDA GPU Build (when `nvcc` is installed)

```bash
cmake -S . -B build/cuda-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DPOISSON_CUDA_MODE=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/cuda-release
```

## CLI Usage (`poisson_solver`)

```bash
./poisson_solver --dim 2 --nx 64 --ny 64 --skew 0.25 --gpu-fraction 0.75 --partitioner bfs --non-ortho 2 --vtk solution.vtk
./poisson_solver --dim 3 --nx 20 --ny 20 --nz 20 --gpu-fraction 0.80 --tol 1e-10
./poisson_solver --msh mesh.msh --gpu-fraction 0.70 --vtk out.vtk
```
