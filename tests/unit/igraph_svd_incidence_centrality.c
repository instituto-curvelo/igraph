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

#include <igraph.h>
#include "test_utilities.h"

int main(void) {
    igraph_t g;
    igraph_vector_t vc, ec, hub, auth, weights;

    /* === Test 1: Null graph (0 vertices) === */
    printf("Null graph (0 vertices):\n");
    igraph_empty(&g, 0, IGRAPH_UNDIRECTED);
    igraph_vector_init(&vc, 0);
    igraph_vector_init(&ec, 0);
    igraph_svd_incidence_centrality(&g, &vc, &ec, NULL, NULL, NULL, 0.5);
    printf("vc: "); print_vector(&vc);
    printf("ec: "); print_vector(&ec);
    igraph_vector_destroy(&ec);
    igraph_vector_destroy(&vc);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 2: Singleton graph (1 vertex, 0 edges) === */
    printf("Singleton graph (1 vertex):\n");
    igraph_empty(&g, 1, IGRAPH_UNDIRECTED);
    igraph_vector_init(&vc, 0);
    igraph_vector_init(&ec, 0);
    igraph_svd_incidence_centrality(&g, &vc, &ec, NULL, NULL, NULL, 0.5);
    printf("vc: "); print_vector(&vc);
    printf("ec: "); print_vector(&ec);
    igraph_vector_destroy(&ec);
    igraph_vector_destroy(&vc);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 3: Undirected path graph (3 vertices: 0-1-2) === */
    printf("Undirected path (0-1-2):\n");
    igraph_small(&g, 3, IGRAPH_UNDIRECTED, 0, 1, 1, 2, -1);
    igraph_vector_init(&vc, 0);
    igraph_vector_init(&ec, 0);
    igraph_svd_incidence_centrality(&g, &vc, &ec, NULL, NULL, NULL, 0.5);
    vector_chop(&vc, 1e-10);
    vector_chop(&ec, 1e-10);
    printf("vc: "); print_vector(&vc);
    printf("ec: "); print_vector(&ec);
    igraph_vector_destroy(&ec);
    igraph_vector_destroy(&vc);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 4: Undirected cycle (4 vertices) — symmetry check === */
    printf("Undirected 4-cycle:\n");
    igraph_small(&g, 4, IGRAPH_UNDIRECTED, 0, 1, 1, 2, 2, 3, 3, 0, -1);
    igraph_vector_init(&vc, 0);
    igraph_vector_init(&ec, 0);
    igraph_svd_incidence_centrality(&g, &vc, &ec, NULL, NULL, NULL, 0.5);
    vector_chop(&vc, 1e-10);
    vector_chop(&ec, 1e-10);
    printf("vc: "); print_vector(&vc);
    printf("ec: "); print_vector(&ec);
    igraph_vector_destroy(&ec);
    igraph_vector_destroy(&vc);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 5: Directed star (hub/authority with alpha=0) === */
    printf("Directed star, hub/auth alpha=0:\n");
    igraph_small(&g, 4, IGRAPH_DIRECTED, 0, 1, 0, 2, 0, 3, -1);
    igraph_vector_init(&hub, 0);
    igraph_vector_init(&auth, 0);
    igraph_svd_incidence_centrality(&g, NULL, NULL, &hub, &auth, NULL, 0.0);
    vector_chop(&hub, 1e-10);
    vector_chop(&auth, 1e-10);
    printf("hub:  "); print_vector(&hub);
    printf("auth: "); print_vector(&auth);
    igraph_vector_destroy(&auth);
    igraph_vector_destroy(&hub);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 6: Weighted edges === */
    printf("Weighted undirected path (0-1-2), weights=[2,3]:\n");
    igraph_small(&g, 3, IGRAPH_UNDIRECTED, 0, 1, 1, 2, -1);
    igraph_vector_init(&weights, 2);
    VECTOR(weights)[0] = 2.0;
    VECTOR(weights)[1] = 3.0;
    igraph_vector_init(&vc, 0);
    igraph_vector_init(&ec, 0);
    igraph_svd_incidence_centrality(&g, &vc, &ec, NULL, NULL, &weights, 0.5);
    vector_chop(&vc, 1e-10);
    vector_chop(&ec, 1e-10);
    printf("vc: "); print_vector(&vc);
    printf("ec: "); print_vector(&ec);
    igraph_vector_destroy(&ec);
    igraph_vector_destroy(&vc);
    igraph_vector_destroy(&weights);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 7: Alpha parameter variation === */
    printf("Directed star, alpha=0.5:\n");
    igraph_small(&g, 4, IGRAPH_DIRECTED, 0, 1, 0, 2, 0, 3, -1);
    igraph_vector_init(&hub, 0);
    igraph_vector_init(&auth, 0);
    igraph_svd_incidence_centrality(&g, NULL, NULL, &hub, &auth, NULL, 0.5);
    vector_chop(&hub, 1e-10);
    vector_chop(&auth, 1e-10);
    printf("hub:  "); print_vector(&hub);
    printf("auth: "); print_vector(&auth);
    igraph_vector_destroy(&auth);
    igraph_vector_destroy(&hub);

    printf("Directed star, alpha=1:\n");
    igraph_vector_init(&hub, 0);
    igraph_vector_init(&auth, 0);
    igraph_svd_incidence_centrality(&g, NULL, NULL, &hub, &auth, NULL, 1.0);
    vector_chop(&hub, 1e-10);
    vector_chop(&auth, 1e-10);
    printf("hub:  "); print_vector(&hub);
    printf("auth: "); print_vector(&auth);
    igraph_vector_destroy(&auth);
    igraph_vector_destroy(&hub);
    igraph_destroy(&g);
    printf("\n");

    /* === Test 8: NULL output parameters === */
    printf("NULL output parameters:\n");
    igraph_small(&g, 3, IGRAPH_UNDIRECTED, 0, 1, 1, 2, -1);
    igraph_svd_incidence_centrality(&g, NULL, NULL, NULL, NULL, NULL, 0.5);
    printf("OK\n");
    igraph_destroy(&g);
    printf("\n");

    VERIFY_FINALLY_STACK();

    /* === Test 9: Invalid alpha === */
    printf("Invalid alpha:\n");
    igraph_small(&g, 3, IGRAPH_UNDIRECTED, 0, 1, 1, 2, -1);
    CHECK_ERROR(
        igraph_svd_incidence_centrality(&g, NULL, NULL, NULL, NULL, NULL, -0.5),
        IGRAPH_EINVAL
    );
    CHECK_ERROR(
        igraph_svd_incidence_centrality(&g, NULL, NULL, NULL, NULL, NULL, 1.5),
        IGRAPH_EINVAL
    );
    igraph_destroy(&g);

    VERIFY_FINALLY_STACK();

    /* === Test 10: Hub/authority on undirected graph === */
    printf("Hub/authority on undirected graph:\n");
    igraph_small(&g, 3, IGRAPH_UNDIRECTED, 0, 1, 1, 2, -1);
    igraph_vector_init(&hub, 0);
    CHECK_ERROR(
        igraph_svd_incidence_centrality(&g, NULL, NULL, &hub, NULL, NULL, 0.5),
        IGRAPH_EINVAL
    );
    igraph_vector_destroy(&hub);
    igraph_destroy(&g);

    VERIFY_FINALLY_STACK();

    return 0;
}
