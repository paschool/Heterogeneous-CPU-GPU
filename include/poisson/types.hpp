#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace poisson {

using Real = double;
using Index = int32_t;

struct Vec3 {
    Real x{0.0};
    Real y{0.0};
    Real z{0.0};

    constexpr Vec3() = default;
    constexpr Vec3(Real x_, Real y_, Real z_ = 0.0) : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator*(Real s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(Real s) const { return {x / s, y / s, z / s}; }

    Vec3& operator+=(const Vec3& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }

    Vec3& operator-=(const Vec3& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }

    Vec3& operator*=(Real s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }

    constexpr Real dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }

    constexpr Vec3 cross(const Vec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }

    Real norm2() const { return dot(*this); }
    Real norm() const { return std::sqrt(norm2()); }
};

inline constexpr Vec3 operator*(Real s, const Vec3& v) { return v * s; }

enum class BoundaryType : uint8_t {
    Dirichlet = 0,
    Neumann = 1,
    Robin = 2
};

struct BoundaryCondition {
    BoundaryType type{BoundaryType::Dirichlet};
    // Dirichlet: phi = value
    // Neumann:   kappa * grad(phi) . n = value
    // Robin:     alpha * phi + kappa * grad(phi) . n = value
    Real value{0.0};
    Real robin_alpha{0.0};
};

enum class PartitionStrategy : uint8_t {
    BFS = 0,
    RCB = 1
};

struct SolverConfig {
    double gpu_fraction{0.75};
    PartitionStrategy partitioner{PartitionStrategy::BFS};
    double tolerance{1e-10};
    int max_iterations{5000};
    int non_orthogonal_correctors{2};
    bool use_jacobi_preconditioner{true};
    bool overlap_halo_communication{true};
    bool verbose{true};
};

struct PartitionMetrics {
    Index total_cells{0};
    Index cpu_cells{0};
    Index gpu_cells{0};
    Index cpu_interior_cells{0};
    Index cpu_interface_cells{0};
    Index gpu_interior_cells{0};
    Index gpu_interface_cells{0};
    Index cut_faces{0};
    Index cpu_halo_cells{0};
    Index gpu_halo_cells{0};
};

struct SolverStats {
    int linear_iterations{0};
    int non_orthogonal_iterations{0};
    double initial_residual{0.0};
    double final_residual{0.0};
    double relative_residual{0.0};
    double assembly_time_ms{0.0};
    double partition_time_ms{0.0};
    double solve_time_ms{0.0};
    bool converged{false};
    std::string backend_name;
    PartitionMetrics partition;
    std::vector<double> residual_history;
};

} // namespace poisson
