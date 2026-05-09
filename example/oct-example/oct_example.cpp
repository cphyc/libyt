/**
 * oct_example.cpp — Mock Dyablo-style oct-AMR simulation using libyt's oct path.
 *
 * Octree structure (mimics a minimal Dyablo run):
 *   Level 0 (root): 3×3×3 = 27 blocks covering [0,1]^3
 *   Level 1 (refined): the center block (index 13) is split into 2^3 = 8 child blocks
 *   Total leaves: 26 (L=0) + 8 (L=1) = 34
 *
 * DataArrayBlock layout — mirrors Dyablo's Kokkos::View<real_t***, LayoutLeft>:
 *   data[cell + var * NML + leaf_local * N_VARS * NML]
 *   where cell = ix + iy * BX + iz * BX * BY  (x-fastest, Fortran order)
 *   NML = BX * BY * BZ = 4 * 4 * 4 = 64 cells per block
 *
 * Variables:
 *   var 0: density   — Gaussian blob centred at (0.5, 0.5, 0.5)
 *   var 1: pressure  — proportional to density (P = 0.1 * rho)
 *
 * MPI distribution: leaves are distributed round-robin across ranks
 *   (leaf i → rank i % nrank).
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "libyt.h"

#ifndef SERIAL_MODE
#include <mpi.h>
#endif

// ─── Simulation constants ────────────────────────────────────────────────────

static constexpr int N0 = 3;       // root grid resolution per dimension (3^3 = 27 root blocks)
static constexpr int BX = 4;       // block dimension X (cells)
static constexpr int BY = 4;       // block dimension Y (cells)
static constexpr int BZ = 4;       // block dimension Z (cells)
static constexpr int NML = BX * BY * BZ;   // cells per block = 64
static constexpr int N_VARS = 2;   // number of hydro variables (density, pressure)
static constexpr double BOX = 1.0; // simulation box side length (code units)
static constexpr int REFINE_BY = 2;// refinement factor
static constexpr int N_TOTAL_STEPS = 3; // total simulation steps

// Index of the root block that is refined (centre block: linear index = 13)
static constexpr int REFINED_IX = 1, REFINED_IY = 1, REFINED_IZ = 1;
static constexpr int REFINED_LINEAR = REFINED_IZ * N0 * N0 + REFINED_IY * N0 + REFINED_IX;

// Root block width and refined block width
static constexpr double DX0 = BOX / N0;         // block side at level 0
static constexpr double DX1 = DX0 / REFINE_BY;  // block side at level 1

// Global total number of leaves
static constexpr int N_LEAVES_TOTAL =
    (N0 * N0 * N0 - 1) + (REFINE_BY * REFINE_BY * REFINE_BY);  // 26 + 8 = 34

// ─── Data structures ─────────────────────────────────────────────────────────

struct OctLeaf {
    int level;
    double center[3];
};

/**
 * Mock DataArrayBlock — mirrors Dyablo's Kokkos::View<real_t***, LayoutLeft>.
 * Storage: data[cell + var * NML + leaf_local * N_VARS * NML]
 * cell   : ix + iy*BX + iz*BX*BY  (x-fastest within block)
 */
struct DataArrayBlock {
    int n_leaves_local;
    std::vector<double> data; // flat 1-D allocation

    DataArrayBlock(int n_leaves)
        : n_leaves_local(n_leaves),
          data(static_cast<std::size_t>(NML) * N_VARS * n_leaves, 0.0) {}

    double& at(int ix, int iy, int iz, int ivar, int ileaf) {
        int cell = ix + iy * BX + iz * BX * BY; // x-fastest (Fortran order within block)
        return data[cell + ivar * NML + ileaf * N_VARS * NML];
    }
};

// ─── Physics helpers ─────────────────────────────────────────────────────────

/** Gaussian density profile centred at (0.5, 0.5, 0.5) with sigma = 0.2. */
static double gaussian(double x, double y, double z, double time) {
    // Centroid drifts slowly with time for a dynamic demo
    const double cx = 0.5 + 0.05 * time;
    const double cy = 0.5;
    const double cz = 0.5;
    const double sigma = 0.2;
    double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz);
    return std::exp(-r2 / (2.0 * sigma * sigma));
}

// ─── Build the global octree leaf list ───────────────────────────────────────

static std::vector<OctLeaf> build_octree() {
    std::vector<OctLeaf> leaves;
    leaves.reserve(N_LEAVES_TOTAL);

    // Level-0 leaves (all root blocks except the one being refined)
    for (int iz = 0; iz < N0; ++iz) {
        for (int iy = 0; iy < N0; ++iy) {
            for (int ix = 0; ix < N0; ++ix) {
                int linear = iz * N0 * N0 + iy * N0 + ix;
                if (linear == REFINED_LINEAR) continue; // replaced by children
                OctLeaf leaf;
                leaf.level = 0;
                leaf.center[0] = (ix + 0.5) * DX0;
                leaf.center[1] = (iy + 0.5) * DX0;
                leaf.center[2] = (iz + 0.5) * DX0;
                leaves.push_back(leaf);
            }
        }
    }

    // Level-1 leaves (8 children of the refined root block)
    const double parent_lx = REFINED_IX * DX0;
    const double parent_ly = REFINED_IY * DX0;
    const double parent_lz = REFINED_IZ * DX0;
    for (int jz = 0; jz < REFINE_BY; ++jz) {
        for (int jy = 0; jy < REFINE_BY; ++jy) {
            for (int jx = 0; jx < REFINE_BY; ++jx) {
                OctLeaf leaf;
                leaf.level = 1;
                leaf.center[0] = parent_lx + (jx + 0.5) * DX1;
                leaf.center[1] = parent_ly + (jy + 0.5) * DX1;
                leaf.center[2] = parent_lz + (jz + 0.5) * DX1;
                leaves.push_back(leaf);
            }
        }
    }

    return leaves;
}

// ─── Fill DataArrayBlock with field values ────────────────────────────────────

static void fill_fields(DataArrayBlock& U,
                        const std::vector<OctLeaf>& local_leaves,
                        double time) {
    for (int il = 0; il < U.n_leaves_local; ++il) {
        const OctLeaf& leaf = local_leaves[il];

        // Cell width at this leaf's level
        double dx = (BOX / N0) / std::pow(2.0, leaf.level) / BX;

        // Left corner of this block
        double lx = leaf.center[0] - 0.5 * BX * dx;
        double ly = leaf.center[1] - 0.5 * BY * dx;
        double lz = leaf.center[2] - 0.5 * BZ * dx;

        for (int iz = 0; iz < BZ; ++iz) {
            for (int iy = 0; iy < BY; ++iy) {
                for (int ix = 0; ix < BX; ++ix) {
                    double x = lx + (ix + 0.5) * dx;
                    double y = ly + (iy + 0.5) * dx;
                    double z = lz + (iz + 0.5) * dx;

                    double rho = gaussian(x, y, z, time);
                    U.at(ix, iy, iz, 0, il) = rho;          // density
                    U.at(ix, iy, iz, 1, il) = 0.1 * rho;    // pressure
                }
            }
        }
    }
}

// ─── main ────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    // ─── MPI initialisation ───────────────────────────────────────────────────
    int myrank = 0;
    int nrank = 1;

#ifndef SERIAL_MODE
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nrank);
#endif

    // ─── Build the global octree (same on all ranks) ──────────────────────────
    const std::vector<OctLeaf> all_leaves = build_octree();
    if (static_cast<int>(all_leaves.size()) != N_LEAVES_TOTAL) {
        fprintf(stderr, "ERROR: unexpected number of leaves: %zu vs %d\n",
                all_leaves.size(), N_LEAVES_TOTAL);
        exit(EXIT_FAILURE);
    }

    // Distribute leaves round-robin to MPI ranks
    std::vector<OctLeaf> local_leaves;
    for (int i = 0; i < N_LEAVES_TOTAL; ++i) {
        if (i % nrank == myrank) local_leaves.push_back(all_leaves[i]);
    }
    const int num_leaves_local = static_cast<int>(local_leaves.size());

    // ─── libyt: 1. initialise ─────────────────────────────────────────────────
    yt_param_libyt param_libyt;
    param_libyt.verbose = YT_VERBOSE_INFO;
    param_libyt.script  = (argc > 1) ? argv[1] : "inline_script";
    param_libyt.check_data = false;

    if (yt_initialize(argc, argv, &param_libyt) != YT_SUCCESS) {
        fprintf(stderr, "ERROR: yt_initialize() failed!\n");
        exit(EXIT_FAILURE);
    }

    // ─── Main simulation loop ─────────────────────────────────────────────────
    double time = 0.0;
    const double dt = 0.1;

    for (int step = 0; step < N_TOTAL_STEPS; ++step) {

        // Fill Dyablo-style DataArrayBlock for local leaves
        DataArrayBlock U(num_leaves_local);
        fill_fields(U, local_leaves, time);

        // ─── libyt: 2. set yt parameters ──────────────────────────────────────
        yt_param_yt param_yt;
        param_yt.frontend     = "yt_libyt";   // placeholder — oct frontend WIP
        param_yt.fig_basename = "OctFig";

        // Physical units (1 kpc in cgs)
        param_yt.length_unit   = 3.0857e21;   // cm
        param_yt.mass_unit     = 1.9885e33;   // g (solar mass)
        param_yt.time_unit     = 3.1557e13;   // s (~1 Myr)
        param_yt.velocity_unit = param_yt.length_unit / param_yt.time_unit;

        param_yt.current_time       = time;
        param_yt.dimensionality     = 3;
        param_yt.refine_by          = REFINE_BY;
        param_yt.cosmological_simulation = 0;

        // Domain: N0*BX cells per side at the root level
        for (int d = 0; d < 3; ++d) {
            param_yt.domain_dimensions[d] = N0 * BX; // 12
            param_yt.domain_left_edge[d]  = 0.0;
            param_yt.domain_right_edge[d] = BOX;
            param_yt.periodicity[d]       = 1;
        }

        // Oct path: no patch grids; fields are declared below
        param_yt.num_grids       = 0;
        param_yt.num_grids_local = 0;
        param_yt.num_fields      = N_VARS;
        param_yt.num_par_types   = 0;

        if (yt_set_Parameters(&param_yt) != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_set_Parameters() failed!\n");
            exit(EXIT_FAILURE);
        }

        // ─── libyt: 3. declare field metadata ────────────────────────────────
        yt_field* field_list;
        if (yt_get_FieldsPtr(&field_list) != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_get_FieldsPtr() failed!\n");
            exit(EXIT_FAILURE);
        }

        field_list[0].field_name      = "density";
        field_list[0].field_type      = "cell-centered";
        field_list[0].field_dtype     = YT_DOUBLE;
        field_list[0].contiguous_in_x = true;
        field_list[0].var_index       = 0; // column 0 in DataArrayBlock

        field_list[1].field_name      = "pressure";
        field_list[1].field_type      = "cell-centered";
        field_list[1].field_dtype     = YT_DOUBLE;
        field_list[1].contiguous_in_x = true;
        field_list[1].var_index       = 1; // column 1 in DataArrayBlock

        // ─── libyt: 4. set oct topology ──────────────────────────────────────
        yt_param_oct param_oct;
        param_oct.num_leaves_total    = N_LEAVES_TOTAL;
        param_oct.num_leaves_local    = num_leaves_local;
        param_oct.block_dimensions[0] = BX;
        param_oct.block_dimensions[1] = BY;
        param_oct.block_dimensions[2] = BZ;

        if (yt_set_OctParameters(&param_oct) != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_set_OctParameters() failed!\n");
            exit(EXIT_FAILURE);
        }

        // ─── libyt: 5. fill local leaf metadata ──────────────────────────────
        yt_oct* octs_local;
        if (yt_get_OctsPtr(&octs_local) != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_get_OctsPtr() failed!\n");
            exit(EXIT_FAILURE);
        }

        for (int i = 0; i < num_leaves_local; ++i) {
            octs_local[i].level  = local_leaves[i].level;
            octs_local[i].pos[0] = local_leaves[i].center[0];
            octs_local[i].pos[1] = local_leaves[i].center[1];
            octs_local[i].pos[2] = local_leaves[i].center[2];
        }

        // ─── libyt: 6. register DataArrayBlock pointer ───────────────────────
        // Pass host pointer directly — libyt wraps it zero-copy as a strided numpy array.
        // Shape exposed to Python: (num_leaves_local, N_VARS, NML)
        // Strides: (N_VARS*NML*8, NML*8, 8) bytes — zero-copy, read-only.
        if (yt_get_OctDataPtr(U.data.data(), YT_DOUBLE) != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_get_OctDataPtr() failed!\n");
            exit(EXIT_FAILURE);
        }

        // ─── libyt: 7. commit ─────────────────────────────────────────────────
        if (yt_commit() != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_commit() failed!\n");
            exit(EXIT_FAILURE);
        }

        // ─── libyt: 8. run inline Python analysis ────────────────────────────
        if (yt_run_Function("yt_inline") != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_run_Function('yt_inline') failed!\n");
            exit(EXIT_FAILURE);
        }

        // ─── libyt: 9. free this time-step's libyt resources ─────────────────
        if (yt_free() != YT_SUCCESS) {
            fprintf(stderr, "ERROR: yt_free() failed!\n");
            exit(EXIT_FAILURE);
        }

        time += dt;
    } // end simulation loop

    // ─── libyt: 10. finalise ──────────────────────────────────────────────────
    if (yt_finalize() != YT_SUCCESS) {
        fprintf(stderr, "ERROR: yt_finalize() failed!\n");
        exit(EXIT_FAILURE);
    }

#ifndef SERIAL_MODE
    MPI_Finalize();
#endif

    return EXIT_SUCCESS;
}
