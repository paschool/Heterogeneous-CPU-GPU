#pragma once

#include "poisson/csr_matrix.hpp"
#include "poisson/mesh.hpp"
#include "poisson/partitioner.hpp"
#include <vector>

namespace poisson {

struct SubdomainSystem {
    // A_local: N_local x N_local square matrix (diagonal + same-domain neighbors)
    // A_halo:  N_local x N_halo coupling matrix (only interface rows have non-zeros)
    CsrMatrix A_local;
    CsrMatrix A_halo;
    std::vector<Real> rhs;
    std::vector<Real> diag_inv;
};

struct CoupledLinearSystem {
    SubdomainSystem cpu;
    SubdomainSystem gpu;
};

class FvmDiscretizer {
public:
    // Discretizes -div(kappa * grad(phi)) = f on the unstructured mesh using
    // cell-centered finite volumes with over-relaxed orthogonal/non-orthogonal decomposition:
    //   S_f = E_f + T_f,  E_f = (|S_f|^2 / (d_PN . S_f)) * d_PN
    // When phi_prev is non-empty, explicit non-orthogonal skewness fluxes (grad(phi)_f . T_f)
    // are evaluated via Green-Gauss cell gradients and placed into the RHS (deferred correction).
    static CoupledLinearSystem assemble(
        const UnstructuredMesh& mesh,
        const PartitionPlan& plan,
        const std::vector<Real>& phi_prev = {});

    // Computes cell-centered gradients via Green-Gauss theorem with linear face interpolation.
    static std::vector<Vec3> compute_cell_gradients(
        const UnstructuredMesh& mesh,
        const std::vector<Real>& phi);
};

} // namespace poisson
