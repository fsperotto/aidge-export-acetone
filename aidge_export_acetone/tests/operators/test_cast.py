"""Test export on Cast nodes."""

import aidge_core as ai
import numpy as np
from hypothesis import given

import aidge_export_acetone.tests.operators.settings  # noqa: F401
from aidge_export_acetone.tests.strategies.nodes import cast_node
from aidge_export_acetone.tests.utils import run_exporter_comparison


@given(cast_node())
def test_cast_export(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test cast export against CPU backend reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors)


@given(cast_node())
def test_cast_export_cpp(node: tuple[ai.GraphView, tuple[np.ndarray, ...]]) -> None:
    """Test cast against C++ export reference."""
    model, tensors = node
    run_exporter_comparison(model, tensors, exporter="aidge_export_cpp")


if __name__ == "__main__":
    # Génère un exemple pour inspection manuelle dans le dossier 'test_cast'
    model, tensors = cast_node().example()
    run_exporter_comparison(model, tensors, output_directory="test_cast")
