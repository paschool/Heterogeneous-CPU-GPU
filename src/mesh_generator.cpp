#include "poisson/mesh_generator.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace poisson {
namespace {

struct FaceKey {
    std::array<Index, 4> nodes{{-1, -1, -1, -1}};
    uint8_t count{0};

    bool operator<(const FaceKey& o) const {
        if (count != o.count) {
            return count < o.count;
        }
        for (uint8_t i = 0; i < count; ++i) {
            if (nodes[i] != o.nodes[i]) {
                return nodes[i] < o.nodes[i];
            }
        }
        return false;
    }
};

FaceKey make_face_key(const std::vector<Index>& verts) {
    FaceKey key;
    key.count = static_cast<uint8_t>(verts.size());
    std::vector<Index> sorted = verts;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size() && i < 4; ++i) {
        key.nodes[i] = sorted[i];
    }
    return key;
}

void build_faces_from_cell_templates(
    UnstructuredMesh& mesh,
    const std::vector<std::vector<std::vector<Index>>>& cell_face_verts) {
    std::map<FaceKey, Index> face_map;

    for (Index cid = 0; cid < static_cast<Index>(cell_face_verts.size()); ++cid) {
        for (const auto& fverts : cell_face_verts[static_cast<size_t>(cid)]) {
            FaceKey key = make_face_key(fverts);
            auto it = face_map.find(key);
            if (it == face_map.end()) {
                Index fid = static_cast<Index>(mesh.faces.size());
                Face f;
                f.vertex_indices = fverts;
                f.owner = cid;
                f.neighbor = -1;
                mesh.faces.push_back(std::move(f));
                mesh.cells[static_cast<size_t>(cid)].face_indices.push_back(fid);
                face_map.emplace(key, fid);
            } else {
                Index fid = it->second;
                mesh.faces[static_cast<size_t>(fid)].neighbor = cid;
                mesh.cells[static_cast<size_t>(cid)].face_indices.push_back(fid);
            }
        }
    }
}

void assign_box_boundary_tags(UnstructuredMesh& mesh, Real lx, Real ly, Real lz) {
    const Real eps = 1e-9 * std::max({lx, ly, (mesh.dimension == 3 ? lz : 0.0), 1.0});
    for (auto& f : mesh.faces) {
        if (!f.is_boundary()) {
            continue;
        }
        if (std::abs(f.centroid.x) < eps) {
            f.boundary_tag = 1;
        } else if (std::abs(f.centroid.x - lx) < eps) {
            f.boundary_tag = 2;
        } else if (std::abs(f.centroid.y) < eps) {
            f.boundary_tag = 3;
        } else if (std::abs(f.centroid.y - ly) < eps) {
            f.boundary_tag = 4;
        } else if (mesh.dimension == 3 && std::abs(f.centroid.z) < eps) {
            f.boundary_tag = 5;
        } else if (mesh.dimension == 3 && std::abs(f.centroid.z - lz) < eps) {
            f.boundary_tag = 6;
        } else {
            f.boundary_tag = 1;
        }
    }
}

} // namespace

UnstructuredMesh MeshGenerator::make_unstructured_2d(
    Index nx, Index ny, Real lx, Real ly, Real skewness, uint32_t seed) {
    if (nx < 1 || ny < 1) {
        throw std::invalid_argument("make_unstructured_2d requires nx >= 1 and ny >= 1");
    }

    UnstructuredMesh mesh;
    mesh.dimension = 2;

    const Real dx = lx / static_cast<Real>(nx);
    const Real dy = ly / static_cast<Real>(ny);
    const Real clamped_skew = std::clamp(skewness, 0.0, 0.45);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);

    auto vid = [&](Index i, Index j) -> Index { return j * (nx + 1) + i; };

    mesh.vertices.resize(static_cast<size_t>((nx + 1) * (ny + 1)));
    for (Index j = 0; j <= ny; ++j) {
        for (Index i = 0; i <= nx; ++i) {
            Real x = static_cast<Real>(i) * dx;
            Real y = static_cast<Real>(j) * dy;
            if (i > 0 && i < nx && j > 0 && j < ny && clamped_skew > 0.0) {
                x += clamped_skew * 0.45 * dx * dist(rng);
                y += clamped_skew * 0.45 * dy * dist(rng);
            }
            mesh.vertices[static_cast<size_t>(vid(i, j))] = Vec3(x, y, 0.0);
        }
    }

    mesh.cells.resize(static_cast<size_t>(2 * nx * ny));
    std::vector<std::vector<std::vector<Index>>> cell_face_verts(mesh.cells.size());

    Index cid = 0;
    for (Index j = 0; j < ny; ++j) {
        for (Index i = 0; i < nx; ++i) {
            const Index v00 = vid(i, j);
            const Index v10 = vid(i + 1, j);
            const Index v11 = vid(i + 1, j + 1);
            const Index v01 = vid(i, j + 1);

            std::array<std::array<Index, 3>, 2> tris;
            if ((i + j) % 2 == 0) {
                tris[0] = {v00, v10, v11};
                tris[1] = {v00, v11, v01};
            } else {
                tris[0] = {v00, v10, v01};
                tris[1] = {v10, v11, v01};
            }

            for (const auto& t : tris) {
                mesh.cells[static_cast<size_t>(cid)].vertex_indices = {t[0], t[1], t[2]};
                cell_face_verts[static_cast<size_t>(cid)] = {
                    {t[0], t[1]},
                    {t[1], t[2]},
                    {t[2], t[0]}
                };
                ++cid;
            }
        }
    }

    build_faces_from_cell_templates(mesh, cell_face_verts);
    mesh.compute_geometry();
    assign_box_boundary_tags(mesh, lx, ly, 0.0);
    return mesh;
}

UnstructuredMesh MeshGenerator::make_unstructured_3d(
    Index nx, Index ny, Index nz, Real lx, Real ly, Real lz, Real skewness, uint32_t seed) {
    if (nx < 1 || ny < 1 || nz < 1) {
        throw std::invalid_argument("make_unstructured_3d requires nx, ny, nz >= 1");
    }

    UnstructuredMesh mesh;
    mesh.dimension = 3;

    const Real dx = lx / static_cast<Real>(nx);
    const Real dy = ly / static_cast<Real>(ny);
    const Real dz = lz / static_cast<Real>(nz);
    const Real clamped_skew = std::clamp(skewness, 0.0, 0.40);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);

    auto vid = [&](Index i, Index j, Index k) -> Index {
        return (k * (ny + 1) + j) * (nx + 1) + i;
    };

    mesh.vertices.resize(static_cast<size_t>((nx + 1) * (ny + 1) * (nz + 1)));
    for (Index k = 0; k <= nz; ++k) {
        for (Index j = 0; j <= ny; ++j) {
            for (Index i = 0; i <= nx; ++i) {
                Real x = static_cast<Real>(i) * dx;
                Real y = static_cast<Real>(j) * dy;
                Real z = static_cast<Real>(k) * dz;
                if (i > 0 && i < nx && j > 0 && j < ny && k > 0 && k < nz && clamped_skew > 0.0) {
                    x += clamped_skew * 0.35 * dx * dist(rng);
                    y += clamped_skew * 0.35 * dy * dist(rng);
                    z += clamped_skew * 0.35 * dz * dist(rng);
                }
                mesh.vertices[static_cast<size_t>(vid(i, j, k))] = Vec3(x, y, z);
            }
        }
    }

    mesh.cells.resize(static_cast<size_t>(5 * nx * ny * nz));
    std::vector<std::vector<std::vector<Index>>> cell_face_verts(mesh.cells.size());

    static constexpr std::array<std::array<int, 4>, 5> kEvenTets = {{
        {{0, 1, 3, 4}}, {{1, 2, 3, 6}}, {{1, 4, 5, 6}}, {{3, 4, 6, 7}}, {{1, 3, 4, 6}}
    }};
    static constexpr std::array<std::array<int, 4>, 5> kOddTets = {{
        {{1, 2, 0, 5}}, {{2, 3, 0, 7}}, {{2, 5, 6, 7}}, {{0, 5, 7, 4}}, {{2, 0, 5, 7}}
    }};

    Index cid = 0;
    for (Index k = 0; k < nz; ++k) {
        for (Index j = 0; j < ny; ++j) {
            for (Index i = 0; i < nx; ++i) {
                const std::array<Index, 8> c = {
                    vid(i, j, k), vid(i + 1, j, k), vid(i + 1, j + 1, k), vid(i, j + 1, k),
                    vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i + 1, j + 1, k + 1), vid(i, j + 1, k + 1)
                };
                const auto& pattern = ((i + j + k) % 2 == 0) ? kEvenTets : kOddTets;
                for (const auto& tet : pattern) {
                    const Index a = c[static_cast<size_t>(tet[0])];
                    const Index b = c[static_cast<size_t>(tet[1])];
                    const Index d0 = c[static_cast<size_t>(tet[2])];
                    const Index d1 = c[static_cast<size_t>(tet[3])];
                    mesh.cells[static_cast<size_t>(cid)].vertex_indices = {a, b, d0, d1};
                    cell_face_verts[static_cast<size_t>(cid)] = {
                        {a, b, d0}, {a, b, d1}, {b, d0, d1}, {d0, a, d1}
                    };
                    ++cid;
                }
            }
        }
    }

    build_faces_from_cell_templates(mesh, cell_face_verts);
    mesh.compute_geometry();
    assign_box_boundary_tags(mesh, lx, ly, lz);
    return mesh;
}

UnstructuredMesh MeshGenerator::load_gmsh_v2(const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in) {
        throw std::runtime_error("Failed to open Gmsh file: " + filepath);
    }

    UnstructuredMesh mesh;
    std::string line;
    std::unordered_map<Index, Index> node_id_to_idx;
    std::vector<std::vector<std::vector<Index>>> cell_face_verts;
    struct BoundaryFacet {
        std::vector<Index> verts;
        Index tag;
    };
    std::vector<BoundaryFacet> bfacets;
    bool has_3d = false;

    while (std::getline(in, line)) {
        if (line == "$Nodes") {
            size_t num_nodes = 0;
            in >> num_nodes;
            mesh.vertices.reserve(num_nodes);
            for (size_t i = 0; i < num_nodes; ++i) {
                Index nid = 0;
                Real x = 0.0, y = 0.0, z = 0.0;
                in >> nid >> x >> y >> z;
                node_id_to_idx[nid] = static_cast<Index>(mesh.vertices.size());
                mesh.vertices.emplace_back(x, y, z);
            }
        } else if (line == "$Elements") {
            size_t num_elems = 0;
            in >> num_elems;
            for (size_t e = 0; e < num_elems; ++e) {
                Index eid = 0, etype = 0, ntags = 0;
                in >> eid >> etype >> ntags;
                Index phys_tag = 1;
                for (Index t = 0; t < ntags; ++t) {
                    Index tag_val = 0;
                    in >> tag_val;
                    if (t == 0) {
                        phys_tag = tag_val;
                    }
                }
                auto read_nodes = [&](int count) {
                    std::vector<Index> v(static_cast<size_t>(count));
                    for (int k = 0; k < count; ++k) {
                        Index nid = 0;
                        in >> nid;
                        v[static_cast<size_t>(k)] = node_id_to_idx.at(nid);
                    }
                    return v;
                };
                if (etype == 1) {
                    bfacets.push_back({read_nodes(2), phys_tag});
                } else if (etype == 2) {
                    auto v = read_nodes(3);
                    if (has_3d) {
                        bfacets.push_back({v, phys_tag});
                    } else {
                        Cell cell;
                        cell.vertex_indices = v;
                        mesh.cells.push_back(std::move(cell));
                        cell_face_verts.push_back({{v[0], v[1]}, {v[1], v[2]}, {v[2], v[0]}});
                    }
                } else if (etype == 3) {
                    auto v = read_nodes(4);
                    if (has_3d) {
                        bfacets.push_back({v, phys_tag});
                    } else {
                        Cell cell;
                        cell.vertex_indices = v;
                        mesh.cells.push_back(std::move(cell));
                        cell_face_verts.push_back({{v[0], v[1]}, {v[1], v[2]}, {v[2], v[3]}, {v[3], v[0]}});
                    }
                } else if (etype == 4) {
                    has_3d = true;
                    auto v = read_nodes(4);
                    Cell cell;
                    cell.vertex_indices = v;
                    mesh.cells.push_back(std::move(cell));
                    cell_face_verts.push_back({{v[0], v[1], v[2]}, {v[0], v[1], v[3]}, {v[1], v[2], v[3]}, {v[2], v[0], v[3]}});
                } else {
                    std::string rest;
                    std::getline(in, rest);
                }
            }
        }
    }

    mesh.dimension = has_3d ? 3 : 2;
    build_faces_from_cell_templates(mesh, cell_face_verts);
    std::map<FaceKey, Index> btag_map;
    for (const auto& bf : bfacets) {
        btag_map[make_face_key(bf.verts)] = bf.tag;
    }
    for (auto& f : mesh.faces) {
        if (f.is_boundary()) {
            auto it = btag_map.find(make_face_key(f.vertex_indices));
            f.boundary_tag = (it != btag_map.end()) ? it->second : 1;
        }
    }
    mesh.compute_geometry();
    return mesh;
}

bool MeshGenerator::write_vtk(
    const std::string& filepath,
    const UnstructuredMesh& mesh,
    const std::vector<Real>& phi,
    const std::vector<Index>* partition_ids,
    const std::vector<Real>* exact_phi) {
    std::ofstream out(filepath);
    if (!out) {
        return false;
    }
    out << "# vtk DataFile Version 3.0\nHeterogeneous CPU+GPU Poisson FVM Solution\nASCII\nDATASET UNSTRUCTURED_GRID\n";
    out << "POINTS " << mesh.vertices.size() << " double\n" << std::setprecision(12);
    for (const auto& v : mesh.vertices) {
        out << v.x << " " << v.y << " " << v.z << "\n";
    }
    size_t total_conn = 0;
    for (const auto& c : mesh.cells) {
        total_conn += 1 + c.vertex_indices.size();
    }
    out << "CELLS " << mesh.cells.size() << " " << total_conn << "\n";
    for (const auto& c : mesh.cells) {
        out << c.vertex_indices.size();
        for (Index vid : c.vertex_indices) {
            out << " " << vid;
        }
        out << "\n";
    }
    out << "CELL_TYPES " << mesh.cells.size() << "\n";
    for (const auto& c : mesh.cells) {
        int vtk_type = 5;
        if (mesh.dimension == 2) {
            vtk_type = (c.vertex_indices.size() == 3) ? 5 : 9;
        } else {
            vtk_type = (c.vertex_indices.size() == 4) ? 10 : 12;
        }
        out << vtk_type << "\n";
    }
    out << "CELL_DATA " << mesh.cells.size() << "\n";
    out << "SCALARS phi double 1\nLOOKUP_TABLE default\n";
    for (Real val : phi) {
        out << val << "\n";
    }
    if (partition_ids && partition_ids->size() == mesh.cells.size()) {
        out << "SCALARS domain_id int 1\nLOOKUP_TABLE default\n";
        for (Index pid : *partition_ids) {
            out << pid << "\n";
        }
    }
    if (exact_phi && exact_phi->size() == mesh.cells.size()) {
        out << "SCALARS abs_error double 1\nLOOKUP_TABLE default\n";
        for (size_t i = 0; i < mesh.cells.size(); ++i) {
            out << std::abs(phi[i] - (*exact_phi)[i]) << "\n";
        }
    }
    return true;
}

} // namespace poisson
