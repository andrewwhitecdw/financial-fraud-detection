import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))

from preprocess_TabFormer_lp import prepare_bipartite_structures


def test_anchor_selects_true_max_degree_above_five():
    """When every A-node has degree > 5, anchor must still be the highest-degree node."""
    edges = []
    edges += [(0, 10 + i) for i in range(6)]  # node 0 -> degree 6
    edges += [(1, 20 + i) for i in range(4)]  # node 1 -> degree 4
    edges += [(2, 30 + i) for i in range(2)]  # node 2 -> degree 2
    edge_list = np.array(edges, dtype=np.int64).T
    info = prepare_bipartite_structures(edge_list)
    assert info["anchor_A"] == 0
    assert info["anchor_degree"] == 6


def test_anchor_tie_break_by_smallest_id():
    """If several A-nodes share the maximum degree, pick the smallest id."""
    edges = []
    edges += [(0, 10 + i) for i in range(6)]  # node 0 -> degree 6
    edges += [(1, 20 + i) for i in range(6)]  # node 1 -> degree 6
    edge_list = np.array(edges, dtype=np.int64).T
    info = prepare_bipartite_structures(edge_list)
    assert info["anchor_A"] == 0
    assert info["anchor_degree"] == 6


def test_anchor_all_degrees_large_no_value_error():
    """
    Regression test: capping max_deg at 5 caused the candidate list to be empty,
    making min() raise ValueError when every A-node had degree > 5.
    """
    edges = []
    for a in range(3):
        edges += [(a, 10 * a + i) for i in range(7)]  # each node -> degree 7
    edge_list = np.array(edges, dtype=np.int64).T
    info = prepare_bipartite_structures(edge_list)
    assert info["anchor_A"] == 0
