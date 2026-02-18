/*
   igraph library.
   Copyright (C) 2025-2026  The igraph development team <igraph@igraph.org>

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 2 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "igraph_centrality.h"

#include "igraph_blas.h"
#include "igraph_interface.h"
#include "igraph_lapack.h"

#include <limits.h>

/* Regularization parameter for numerical stability. */
#define SVD_INCIDENCE_REGULARIZATION 1e-8

/* Eigenvalue threshold: eigenvalues below this are treated as zero. */
#define SVD_INCIDENCE_TOLERANCE 1e-12

/**
 * Build the oriented incidence matrix B (n x m).
 *
 * For directed graphs:   B[from, e] = -w,  B[to, e] = +w
 * For undirected graphs:  B[from, e] = +w,  B[to, e] = +w
 *
 * Self-loops contribute only once: B[v, e] = w for directed, B[v, e] = w for
 * undirected.
 */
static igraph_error_t igraph_i_svd_incidence_build_matrix(
    const igraph_t *graph,
    const igraph_vector_t *weights,
    igraph_matrix_t *B
) {
    igraph_int_t no_of_nodes = igraph_vcount(graph);
    igraph_int_t no_of_edges = igraph_ecount(graph);
    igraph_bool_t directed = igraph_is_directed(graph);
    igraph_int_t from, to;

    IGRAPH_CHECK(igraph_matrix_resize(B, no_of_nodes, no_of_edges));
    igraph_matrix_null(B);

    for (igraph_int_t e = 0; e < no_of_edges; e++) {
        igraph_real_t w = weights ? VECTOR(*weights)[e] : 1.0;
        IGRAPH_CHECK(igraph_edge(graph, e, &from, &to));

        if (from == to) {
            /* Self-loop: single entry. */
            MATRIX(*B, from, e) = w;
        } else if (directed) {
            MATRIX(*B, from, e) = -w;
            MATRIX(*B, to, e) = w;
        } else {
            MATRIX(*B, from, e) = w;
            MATRIX(*B, to, e) = w;
        }
    }

    return IGRAPH_SUCCESS;
}

/**
 * Compute the pseudoinverse diagonal from a symmetric Laplacian matrix.
 *
 * Given a symmetric matrix L, computes:
 *   diag[i] = sum_k eigvec[i,k]^2 / (eigval[k] + tau)
 * for all eigenvalues above the tolerance threshold.
 *
 * This gives the diagonal of L^+ (the Moore-Penrose pseudoinverse).
 */
static igraph_error_t igraph_i_svd_incidence_laplacian_diag(
    const igraph_matrix_t *L,
    igraph_vector_t *diag
) {
    igraph_int_t n = igraph_matrix_nrow(L);
    igraph_vector_t eigenvalues;
    igraph_matrix_t eigenvectors;

    IGRAPH_VECTOR_INIT_FINALLY(&eigenvalues, 0);
    IGRAPH_CHECK(igraph_matrix_init(&eigenvectors, 0, 0));
    IGRAPH_FINALLY(igraph_matrix_destroy, &eigenvectors);

    IGRAPH_CHECK(igraph_lapack_dsyevr(
                     L, IGRAPH_LAPACK_DSYEV_ALL,
                     /* vl= */ 0, /* vu= */ 0, /* vestimate= */ 0,
                     /* il= */ 0, /* iu= */ 0, /* abstol= */ 0,
                     &eigenvalues, &eigenvectors, /* support= */ NULL
                 ));

    IGRAPH_CHECK(igraph_vector_resize(diag, n));
    igraph_vector_null(diag);

    {
        igraph_int_t nev = igraph_vector_size(&eigenvalues);
        for (igraph_int_t k = 0; k < nev; k++) {
            igraph_real_t eval = VECTOR(eigenvalues)[k];
            igraph_real_t denom;
            if (eval <= SVD_INCIDENCE_TOLERANCE) {
                continue;
            }
            denom = eval + SVD_INCIDENCE_REGULARIZATION;
            for (igraph_int_t i = 0; i < n; i++) {
                igraph_real_t evec_ik = MATRIX(eigenvectors, i, k);
                VECTOR(*diag)[i] += evec_ik * evec_ik / denom;
            }
        }
    }

    igraph_matrix_destroy(&eigenvectors);
    igraph_vector_destroy(&eigenvalues);
    IGRAPH_FINALLY_CLEAN(2);

    return IGRAPH_SUCCESS;
}

/**
 * Compute hub and authority scores from vertex and edge centralities.
 *
 * Hub score:       h(i) = alpha * C_v(i) + (1 - alpha) * sum_{e in out(i)} C_e(e)
 * Authority score: a(i) = alpha * C_v(i) + (1 - alpha) * sum_{e in in(i)}  C_e(e)
 *
 * Both are max-normalized to [0, 1].
 */
static igraph_error_t igraph_i_svd_incidence_hub_authority(
    const igraph_t *graph,
    const igraph_vector_t *vertex_scores,
    const igraph_vector_t *edge_scores,
    igraph_real_t alpha,
    igraph_vector_t *hub_scores,
    igraph_vector_t *authority_scores
) {
    igraph_int_t no_of_nodes = igraph_vcount(graph);
    igraph_vector_int_t incident_eids;

    IGRAPH_CHECK(igraph_vector_int_init(&incident_eids, 0));
    IGRAPH_FINALLY(igraph_vector_int_destroy, &incident_eids);

    if (hub_scores) {
        IGRAPH_CHECK(igraph_vector_resize(hub_scores, no_of_nodes));
        for (igraph_int_t v = 0; v < no_of_nodes; v++) {
            igraph_real_t edge_sum = 0.0;
            igraph_int_t n_inc;

            IGRAPH_CHECK(igraph_incident(
                             graph, &incident_eids, v, IGRAPH_OUT, IGRAPH_LOOPS_ONCE
                         ));
            n_inc = igraph_vector_int_size(&incident_eids);
            for (igraph_int_t j = 0; j < n_inc; j++) {
                edge_sum += VECTOR(*edge_scores)[VECTOR(incident_eids)[j]];
            }
            VECTOR(*hub_scores)[v] =
                alpha * VECTOR(*vertex_scores)[v] + (1.0 - alpha) * edge_sum;
        }
        {
            igraph_real_t max_val = igraph_vector_max(hub_scores);
            if (max_val > 0) {
                igraph_vector_scale(hub_scores, 1.0 / max_val);
            }
        }
    }

    if (authority_scores) {
        IGRAPH_CHECK(igraph_vector_resize(authority_scores, no_of_nodes));
        for (igraph_int_t v = 0; v < no_of_nodes; v++) {
            igraph_real_t edge_sum = 0.0;
            igraph_int_t n_inc;

            IGRAPH_CHECK(igraph_incident(
                             graph, &incident_eids, v, IGRAPH_IN, IGRAPH_LOOPS_ONCE
                         ));
            n_inc = igraph_vector_int_size(&incident_eids);
            for (igraph_int_t j = 0; j < n_inc; j++) {
                edge_sum += VECTOR(*edge_scores)[VECTOR(incident_eids)[j]];
            }
            VECTOR(*authority_scores)[v] =
                alpha * VECTOR(*vertex_scores)[v] + (1.0 - alpha) * edge_sum;
        }
        {
            igraph_real_t max_val = igraph_vector_max(authority_scores);
            if (max_val > 0) {
                igraph_vector_scale(authority_scores, 1.0 / max_val);
            }
        }
    }

    igraph_vector_int_destroy(&incident_eids);
    IGRAPH_FINALLY_CLEAN(1);

    return IGRAPH_SUCCESS;
}

/**
 * \function igraph_svd_incidence_centrality
 * \brief Vertex and edge centrality based on the SVD of the incidence matrix.
 *
 * \experimental
 *
 * Computes vertex centrality, edge centrality, and hub/authority scores
 * from the singular value decomposition (SVD) of the oriented incidence
 * matrix, following the framework of Franco et al. (2026).
 *
 * <para>The oriented incidence matrix \c B of a graph with \c n vertices
 * and \c m edges is an \c n by \c m matrix. For a directed graph,
 * \c B[u,e] = -w and \c B[v,e] = +w for an edge \c e = (u,v) with
 * weight \c w. For an undirected graph, both entries are \c +w.</para>
 *
 * <para>The vertex and edge Hodge Laplacians are \c L_0 = B B^T and
 * \c L_1 = B^T B. The vertex centrality \c C_v(i) is the \c i-th
 * diagonal element of the Moore-Penrose pseudoinverse of \c L_0, and
 * the edge centrality \c C_e(e) is the \c e-th diagonal element of the
 * pseudoinverse of \c L_1. These are computed via eigendecomposition
 * of the symmetric Laplacians.</para>
 *
 * <para>For directed graphs, hub and authority scores combine vertex and
 * edge centralities using a convex parameter \p alpha:
 * <code>hub(i) = alpha * C_v(i) + (1 - alpha) * sum_{e in out(i)} C_e(e)</code>,
 * <code>auth(i) = alpha * C_v(i) + (1 - alpha) * sum_{e in in(i)} C_e(e)</code>,
 * each max-normalized to [0, 1].</para>
 *
 * <para>Reference: J. L. Franco, T. Peron, A. Dal Col, F. Petronetto,
 * F. A. N. Verri, E. K. Tokuda, L. G. Nonato,
 * "SVD Incidence Centrality: A Unified Spectral Framework for Node and
 * Edge Analysis in Directed Networks and Hypergraphs," 2026,
 * https://arxiv.org/abs/2602.15736 .</para>
 *
 * \param graph The input graph. It can be directed or undirected.
 *   Hub and authority scores require a directed graph.
 * \param vertex_centrality Pointer to an initialized vector, the raw
 *   vertex centrality scores \c C_v(i) are stored here. May be \c NULL
 *   if not needed.
 * \param edge_centrality Pointer to an initialized vector, the raw
 *   edge centrality scores \c C_e(e) are stored here. May be \c NULL
 *   if not needed.
 * \param hub_scores Pointer to an initialized vector, the hub scores
 *   are stored here. Requires a directed graph. May be \c NULL if not
 *   needed.
 * \param authority_scores Pointer to an initialized vector, the authority
 *   scores are stored here. Requires a directed graph. May be \c NULL
 *   if not needed.
 * \param weights Optional edge weight vector. If \c NULL, all edges are
 *   assumed to have weight 1.
 * \param alpha The convex combination parameter for hub and authority
 *   scores. Must be in [0, 1]. A value of 0 uses only edge centralities,
 *   a value of 1 uses only vertex centralities. Ignored when neither
 *   \p hub_scores nor \p authority_scores is requested.
 * \return Error code.
 *
 * Time complexity: O(n^2 m + n^3 + m^3), dominated by the matrix
 * multiplications and eigendecompositions, where \c n is the number of
 * vertices and \c m is the number of edges.
 *
 * \sa \ref igraph_hub_and_authority_scores() for the HITS-based approach,
 * \ref igraph_eigenvector_centrality() for eigenvector centrality.
 */
igraph_error_t igraph_svd_incidence_centrality(
    const igraph_t *graph,
    igraph_vector_t *vertex_centrality,
    igraph_vector_t *edge_centrality,
    igraph_vector_t *hub_scores,
    igraph_vector_t *authority_scores,
    const igraph_vector_t *weights,
    igraph_real_t alpha
) {
    igraph_int_t no_of_nodes = igraph_vcount(graph);
    igraph_int_t no_of_edges = igraph_ecount(graph);

    /* --- Input validation --- */

    if (alpha < 0 || alpha > 1) {
        IGRAPH_ERROR("Alpha parameter must be in [0, 1].", IGRAPH_EINVAL);
    }

    if (weights && igraph_vector_size(weights) != no_of_edges) {
        IGRAPH_ERROR("Weight vector length does not match number of edges.",
                     IGRAPH_EINVAL);
    }

    if ((hub_scores || authority_scores) && !igraph_is_directed(graph)) {
        IGRAPH_ERROR("Hub and authority scores are only defined for directed graphs.",
                     IGRAPH_EINVAL);
    }

    /* Overflow guard: LAPACK requires int dimensions. */
    if (no_of_nodes > INT_MAX || no_of_edges > INT_MAX) {
        IGRAPH_ERROR("Graph too large for dense eigendecomposition.",
                     IGRAPH_EOVERFLOW);
    }

    /* --- Trivial cases --- */

    if (no_of_nodes == 0) {
        if (vertex_centrality) {
            igraph_vector_clear(vertex_centrality);
        }
        if (edge_centrality) {
            igraph_vector_clear(edge_centrality);
        }
        if (hub_scores) {
            igraph_vector_clear(hub_scores);
        }
        if (authority_scores) {
            igraph_vector_clear(authority_scores);
        }
        return IGRAPH_SUCCESS;
    }

    if (no_of_edges == 0) {
        if (vertex_centrality) {
            IGRAPH_CHECK(igraph_vector_resize(vertex_centrality, no_of_nodes));
            igraph_vector_null(vertex_centrality);
        }
        if (edge_centrality) {
            igraph_vector_clear(edge_centrality);
        }
        if (hub_scores) {
            IGRAPH_CHECK(igraph_vector_resize(hub_scores, no_of_nodes));
            igraph_vector_null(hub_scores);
        }
        if (authority_scores) {
            IGRAPH_CHECK(igraph_vector_resize(authority_scores, no_of_nodes));
            igraph_vector_null(authority_scores);
        }
        return IGRAPH_SUCCESS;
    }

    /* --- Main computation --- */
    {
        igraph_matrix_t B, L;
        igraph_vector_t v_diag, e_diag;
        igraph_bool_t need_vertex, need_edge;

        /* Determine which raw centralities we need. */
        need_vertex = (vertex_centrality != NULL) ||
                      (hub_scores != NULL) ||
                      (authority_scores != NULL);
        need_edge   = (edge_centrality != NULL) ||
                      (hub_scores != NULL) ||
                      (authority_scores != NULL);

        /* Build oriented incidence matrix B (n x m).
         * Finally stack order (bottom to top): B, v_diag, e_diag.
         * All three are destroyed in reverse order at the end. */
        IGRAPH_CHECK(igraph_matrix_init(&B, 0, 0));
        IGRAPH_FINALLY(igraph_matrix_destroy, &B);
        IGRAPH_CHECK(igraph_i_svd_incidence_build_matrix(graph, weights, &B));

        /* Vertex centrality: eigendecomposition of L0 = B B^T. */
        IGRAPH_VECTOR_INIT_FINALLY(&v_diag, 0);
        if (need_vertex) {
            IGRAPH_CHECK(igraph_matrix_init(&L, no_of_nodes, no_of_nodes));
            IGRAPH_FINALLY(igraph_matrix_destroy, &L);
            IGRAPH_CHECK(igraph_blas_dgemm(
                             /* transpose_a= */ false, /* transpose_b= */ true,
                             /* alpha= */ 1.0, &B, &B,
                             /* beta= */ 0.0, &L
                         ));
            IGRAPH_CHECK(igraph_i_svd_incidence_laplacian_diag(&L, &v_diag));
            igraph_matrix_destroy(&L);
            IGRAPH_FINALLY_CLEAN(1);
        }

        /* Edge centrality: eigendecomposition of L1 = B^T B. */
        IGRAPH_VECTOR_INIT_FINALLY(&e_diag, 0);
        if (need_edge) {
            IGRAPH_CHECK(igraph_matrix_init(&L, no_of_edges, no_of_edges));
            IGRAPH_FINALLY(igraph_matrix_destroy, &L);
            IGRAPH_CHECK(igraph_blas_dgemm(
                             /* transpose_a= */ true, /* transpose_b= */ false,
                             /* alpha= */ 1.0, &B, &B,
                             /* beta= */ 0.0, &L
                         ));
            IGRAPH_CHECK(igraph_i_svd_incidence_laplacian_diag(&L, &e_diag));
            igraph_matrix_destroy(&L);
            IGRAPH_FINALLY_CLEAN(1);
        }

        /* Store vertex centrality output (raw pseudoinverse diagonal). */
        if (vertex_centrality) {
            IGRAPH_CHECK(igraph_vector_update(vertex_centrality, &v_diag));
        }

        /* Store edge centrality output. */
        if (edge_centrality) {
            IGRAPH_CHECK(igraph_vector_update(edge_centrality, &e_diag));
        }

        /* Hub and authority scores. */
        if (hub_scores || authority_scores) {
            IGRAPH_CHECK(igraph_i_svd_incidence_hub_authority(
                             graph, &v_diag, &e_diag, alpha,
                             hub_scores, authority_scores
                         ));
        }

        /* Destroy in reverse order: e_diag, v_diag, B. */
        igraph_vector_destroy(&e_diag);
        igraph_vector_destroy(&v_diag);
        igraph_matrix_destroy(&B);
        IGRAPH_FINALLY_CLEAN(3);
    }

    return IGRAPH_SUCCESS;
}
