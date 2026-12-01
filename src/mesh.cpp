#include "poisson/mesh.hpp"
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace poisson {

void UnstructuredMesh::compute_geometry() {
    // Step 1: Compute face centroids and unsigned face area vectors
    for (auto& face : faces) {
        if (face.vertex_indices.empty()) {
            throw std::runtime_error("Face has no vertices");
        }
        Vec3 c{};
        for (Index vid : face.vertex_indices) {
            c += vertices[static_cast<size_t>(vid)];
        }
        c = c / static_cast<Real>(face.vertex_indices.size());
        face.centroid = c;

        if (dimension == 2) {
            if (face.vertex_indices.size() != 2) {
                throw std::runtime_error("2D face must have exactly 2 vertices");
            }
            const Vec3& v0 = vertices[static_cast<size_t>(face.vertex_indices[0])];
            const Vec3& v1 = vertices[static_cast<size_t>(face.vertex_indices[1])];
            const Vec3 edge = v1 - v0;
            face.area_vector = Vec3(edge.y, -edge.x, 0.0);
            face.area = face.area_vector.norm();
            face.normal = (face.area > 0.0) ? (face.area_vector / face.area) : Vec3{};
        } else {
            if (face.vertex_indices.size() < 3) {
                throw std::runtime_error("3D face must have at least 3 vertices");
            }
            Vec3 s{};
            const size_t n = face.vertex_indices.size();
            for (size_t i = 0; i < n; ++i) {
                const Vec3& v0 = vertices[static_cast<size_t>(face.vertex_indices[i])];
                const Vec3& v1 = vertices[static_cast<size_t>(face.vertex_indices[(i + 1) % n])];
                s += 0.5 * (v0 - c).cross(v1 - c);
            }
            face.area_vector = s;
            face.area = s.norm();
            face.normal = (face.area > 0.0) ? (s / face.area) : Vec3{};
        }
    }

    // Step 2: Compute cell centroids and volumes using star-shaped decomposition
    for (auto& cell : cells) {
        if (cell.face_indices.empty()) {
            throw std::runtime_error("Cell has no faces");
        }

        Vec3 anchor{};
        if (!cell.vertex_indices.empty()) {
            for (Index vid : cell.vertex_indices) {
                anchor += vertices[static_cast<size_t>(vid)];
            }
            anchor = anchor / static_cast<Real>(cell.vertex_indices.size());
        } else {
            std::unordered_set<Index> uniq;
            for (Index fid : cell.face_indices) {
                for (Index vid : faces[static_cast<size_t>(fid)].vertex_indices) {
                    if (uniq.insert(vid).second) {
                        anchor += vertices[static_cast<size_t>(vid)];
                    }
                }
            }
            anchor = anchor / static_cast<Real>(uniq.size());
        }

        Real vol_sum = 0.0;
        Vec3 centroid_sum{};

        for (Index fid : cell.face_indices) {
            const Face& f = faces[static_cast<size_t>(fid)];
            if (dimension == 2) {
                const Vec3& v0 = vertices[static_cast<size_t>(f.vertex_indices[0])];
                const Vec3& v1 = vertices[static_cast<size_t>(f.vertex_indices[1])];
                const Real tri_area = 0.5 * std::abs((v0 - anchor).x * (v1 - anchor).y -
                                                     (v0 - anchor).y * (v1 - anchor).x);
                const Vec3 tri_centroid = (anchor + v0 + v1) / 3.0;
                vol_sum += tri_area;
                centroid_sum += tri_area * tri_centroid;
            } else {
                const size_t n = f.vertex_indices.size();
                for (size_t i = 0; i < n; ++i) {
                    const Vec3& v0 = vertices[static_cast<size_t>(f.vertex_indices[i])];
                    const Vec3& v1 = vertices[static_cast<size_t>(f.vertex_indices[(i + 1) % n])];
                    const Real tet_vol = std::abs((f.centroid - anchor).dot((v0 - anchor).cross(v1 - anchor))) / 6.0;
                    const Vec3 tet_centroid = 0.25 * (anchor + f.centroid + v0 + v1);
                    vol_sum += tet_vol;
                    centroid_sum += tet_vol * tet_centroid;
                }
            }
        }

        cell.volume = vol_sum;
        cell.centroid = (vol_sum > 0.0) ? (centroid_sum / vol_sum) : anchor;
    }

    // Step 3: Orient every face area vector from owner toward neighbor (or outward)
    for (auto& face : faces) {
        const Vec3 d = face.centroid - cells[static_cast<size_t>(face.owner)].centroid;
        if (d.dot(face.area_vector) < 0.0) {
            face.area_vector = -1.0 * face.area_vector;
            face.normal = -1.0 * face.normal;
        }
    }
}

bool UnstructuredMesh::validate(std::string* error_message) const {
    auto fail = [&](const std::string& msg) {
        if (error_message) {
            *error_message = msg;
        }
        return false;
    };

    if (dimension != 2 && dimension != 3) {
        return fail("Mesh dimension must be 2 or 3");
    }
    if (cells.empty() || faces.empty() || vertices.empty()) {
        return fail("Mesh has empty vertices, faces, or cells");
    }
    for (size_t c = 0; c < cells.size(); ++c) {
        if (cells[c].volume <= 0.0 || !std::isfinite(cells[c].volume)) {
            std::ostringstream oss;
            oss << "Invalid volume on cell " << c << ": " << cells[c].volume;
            return fail(oss.str());
        }
        if (cells[c].diffusivity <= 0.0) {
            std::ostringstream oss;
            oss << "Non-positive diffusivity on cell " << c;
            return fail(oss.str());
        }
    }
    for (size_t f = 0; f < faces.size(); ++f) {
        const auto& face = faces[f];
        if (face.owner < 0 || face.owner >= num_cells()) {
            return fail("Face has invalid owner index");
        }
        if (face.neighbor >= num_cells()) {
            return fail("Face has invalid neighbor index");
        }
        if (face.area <= 0.0 || !std::isfinite(face.area)) {
            return fail("Face has non-positive area");
        }
        if (!face.is_boundary()) {
            const Vec3 d = cells[static_cast<size_t>(face.neighbor)].centroid -
                           cells[static_cast<size_t>(face.owner)].centroid;
            if (d.dot(face.area_vector) <= 0.0) {
                std::ostringstream oss;
                oss << "Face " << f << " fails positive orthogonality condition (d . S_f <= 0)";
                return fail(oss.str());
            }
        }
    }
    return true;
}

Real UnstructuredMesh::total_volume() const {
    Real total = 0.0;
    for (const auto& c : cells) {
        total += c.volume;
    }
    return total;
}

Index UnstructuredMesh::interior_face_count() const {
    Index count = 0;
    for (const auto& f : faces) {
        if (!f.is_boundary()) {
            ++count;
        }
    }
    return count;
}

Index UnstructuredMesh::boundary_face_count() const {
    Index count = 0;
    for (const auto& f : faces) {
        if (f.is_boundary()) {
            ++count;
        }
    }
    return count;
}

BoundaryCondition UnstructuredMesh::get_boundary_condition(Index tag, const Vec3& face_centroid) const {
    if (boundary_evaluator) {
        return boundary_evaluator(tag, face_centroid);
    }
    auto it = boundary_conditions.find(tag);
    if (it != boundary_conditions.end()) {
        return it->second;
    }
    return BoundaryCondition{};
}

} // namespace poisson
