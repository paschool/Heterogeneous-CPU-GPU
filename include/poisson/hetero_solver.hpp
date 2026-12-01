#pragma once

#include "poisson/mesh.hpp"
#include "poisson/types.hpp"
#include <vector>

namespace poisson {

class HeterogeneousPoissonSolver {
public:
    // Solves -div(kappa * grad(phi)) = f on an unstructured mesh using a coupled
    // heterogeneous CPU (OpenMP) + GPU (CUDA or fallback) Preconditioned Conjugate Gradient
    // solver with optional deferred non-orthogonal skewness correction.
    SolverStats solve(
        const UnstructuredMesh& mesh,
        const SolverConfig& config,
        std::vector<Real>& phi_out) const;
};

} // namespace poisson
