"""Unit tests for Tabular MoE Architecture.

Re-exports and runs tests from test_gating and test_moe_evaluator
for issue #13, #14, and #15 compliance.
"""

from tests.test_gating import (  # noqa: F401
    gating_network,
    test_compute_moe_loss_gradient_flow,
    test_initial_uniform_routing,
    test_input_dimension_validation,
    test_invariant_2_softmax_partition_of_unity,
    test_invariant_3_convex_probability_bounds,
    test_invariant_5_numerical_stability_extreme_inputs,
)
from tests.test_moe_evaluator import (  # noqa: F401
    mock_models,
    mock_test_data,
    test_invariant_6_test_set_non_contamination,
)
