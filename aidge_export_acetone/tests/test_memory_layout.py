"""Test exported memory layouts and generated C."""

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import aidge_backend_cpu  # noqa: F401
import aidge_core as ai
import numpy as np
import pytest

import aidge_export_acetone
from aidge_export_acetone.export import _mem_info_to_bytes, scheduler_export


def _scheduler(nodes, dims, backend="cpu"):
    model = ai.sequential(nodes)
    model.set_backend(backend)
    model.set_datatype(ai.dtype.float32)
    model.forward_dims([dims])
    scheduler = ai.SequentialScheduler(model)
    scheduler.generate_scheduling()
    return scheduler


def relu_sigmoid():
    return _scheduler([ai.ReLU(name="r0"), ai.Sigmoid(name="s1")], [1, 2, 3, 4])


def conv():
    return _scheduler(
        [ai.PaddedConv2D(3, 8, [5, 5], padding_dims=[2, 2, 2, 2], name="c0")],
        [1, 3, 8, 8],
    )


def float_to_int64():
    scheduler = _scheduler(
        [ai.ReLU(name="r0"), ai.Cast(ai.dtype.int64, name="c1")],
        [1, 2, 3, 4],
    )
    out = scheduler.graph_view().get_node("c1").get_operator().get_output(0)
    out.set_datatype(ai.dtype.int64)
    return scheduler


def _peak(peak):
    return max(peak) if isinstance(peak, list) else peak


@pytest.mark.parametrize("model", [relu_sigmoid, conv, float_to_int64])
def test_optimized_mem_info(model):
    """generate_optimized_memory_info is already in bytes: nothing to change."""
    peak, mem_info = ai.mem_info.generate_optimized_memory_info(
        model(), wrapping=False
    )
    offsets = [i["offset"] for infos in mem_info.values() for i in infos]

    assert _mem_info_to_bytes(peak, mem_info) == _peak(peak)
    assert [i["offset"] for infos in mem_info.values() for i in infos] == offsets


@pytest.mark.parametrize("model", [relu_sigmoid, conv, float_to_int64])
def test_default_mem_info(model):
    """compute_default_mem_info counts elements: buffers must not overlap."""
    peak, mem_info = ai.mem_info.compute_default_mem_info(model())
    peak = _mem_info_to_bytes(peak, mem_info)

    sizes = {ai.dtype.float32: 4, ai.dtype.int64: 8}
    buffers = sorted(
        (info["offset"], math.prod(t.dims) * sizes[t.dtype])
        for node, infos in mem_info.items()
        if node.type() != "Producer"
        for i, info in enumerate(infos)
        for t in [node.get_operator().get_output(i)]
    )
    for (offset, size), (next_offset, _) in zip(buffers, buffers[1:]):
        assert offset + size <= next_offset
    assert buffers[-1][0] + buffers[-1][1] <= peak


def test_mem_too_small():
    peak, mem_info = ai.mem_info.generate_optimized_memory_info(
        relu_sigmoid(), wrapping=False
    )
    with pytest.raises(RuntimeError):
        _mem_info_to_bytes(_peak(peak) - 1, mem_info)


def test_generated_mem_size():
    """The mem array of forward.c has the size given by the memory manager."""
    scheduler = _scheduler(
        [ai.ReLU(name="r0"), ai.Sigmoid(name="s1")],
        [1, 2, 3, 4],
        backend=aidge_export_acetone.ExportLibAcetone._name,
    )
    peak, _ = ai.mem_info.generate_optimized_memory_info(scheduler, wrapping=False)

    with tempfile.TemporaryDirectory() as d:
        scheduler_export(
            scheduler,
            d,
            aidge_export_acetone.ExportLibAcetone,
            memory_manager=ai.mem_info.generate_optimized_memory_info,
            memory_manager_args={"wrapping": False},
        )
        forward = (Path(d) / "dnn" / "src" / "forward.c").read_text()

    mem_size = re.search(r"static unsigned char mem\[(\d+)\]", forward).group(1)
    assert int(mem_size) == _peak(peak)


def _run_generated_c(scheduler, tmp_path, body, *, dev_mode=False):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("requires a C compiler")

    scheduler_export(
        scheduler, tmp_path, aidge_export_acetone.ExportLibAcetone, dev_mode=dev_mode
    )
    harness = tmp_path / "probe.c"
    harness.write_text(
        '#include <stdint.h>\n#include "include/forward.h"\n'
        'int main(void) {\n' + body + '\nreturn 0;\n}\n'
    )
    executable = tmp_path / "probe"
    forward = tmp_path / "dnn/src/forward.c"
    subprocess.run(
        [compiler, "-std=c11", "-O0", "-I", str(tmp_path / "dnn"),
         str(forward), str(harness), "-lm", "-o", str(executable)],
        check=True,
    )
    subprocess.run([str(executable)], cwd=tmp_path, check=True)
    return forward.read_text()


@pytest.mark.parametrize("pool_type", [ai.MaxPooling2D, ai.PaddedMaxPooling2D])
def test_generated_maxpool_skips_unused_indices(tmp_path, pool_type):
    scheduler = _scheduler(
        [pool_type([2, 2], name="pool"), ai.ReLU(name="relu")],
        [1, 1, 4, 4],
        backend=aidge_export_acetone.ExportLibAcetone._name,
    )
    peak, mem_info = ai.mem_info.generate_optimized_memory_info(
        scheduler, wrapping=False, memory_alignment=8
    )
    pool = scheduler.graph_view().get_node("pool")
    if pool_type is ai.MaxPooling2D:
        assert mem_info[pool][1]["size"] == 0
        reason = "memory plan leaves output port 1 (indices) unallocated"
    else:
        assert pool.get_operator().nb_outputs() == 1
        reason = "this operator has no indices output port"
    forward = _run_generated_c(
        scheduler, tmp_path,
        """
        float input[16], *output;
        const float expected[] = {5, 6, 7, 9, 10, 11, 13, 14, 15};
        for (int i = 0; i < 16; ++i) input[i] = (float)i;
        model_forward(input, &output);
        for (int i = 0; i < 9; ++i) if (output[i] != expected[i]) return 1;
        """,
        dev_mode=True,
    )
    assert "pool_output_1" not in forward
    assert "max_idx" not in forward
    assert reason in forward
    assert f"static unsigned char mem[{_peak(peak)}]" in forward


def test_generated_maxpool_preserves_used_indices(tmp_path):
    scheduler = _scheduler(
        [ai.MaxPooling2D([2, 2], name="pool")],
        [1, 1, 3, 3],
        backend=aidge_export_acetone.ExportLibAcetone._name,
    )
    graph = scheduler.graph_view()
    pool = graph.get_node("pool")
    graph.set_ordered_outputs([ai.Port(pool, 0), ai.Port(pool, 1)])
    scheduler.generate_scheduling()
    _run_generated_c(
        scheduler, tmp_path,
        """
        float input[] = {0, 1, 2, 3, 4, 5, 6, 7, 8}, *values;
        int64_t *indices;
        const int64_t expected[] = {4, 5, 7, 8};
        model_forward(input, &values, &indices);
        for (int i = 0; i < 4; ++i)
            if (indices[i] != expected[i] || values[i] != input[indices[i]]) return 1;
        """,
    )


def test_generated_cast_reads_previous_output_and_aligns_result(tmp_path):
    scheduler = _scheduler(
        [ai.ReLU(name="relu"), ai.Cast(ai.dtype.int64, name="cast")],
        [1, 3],
        backend=aidge_export_acetone.ExportLibAcetone._name,
    )
    _run_generated_c(
        scheduler, tmp_path,
        """
        float input[] = {-1.25f, 2.75f, 7.5f};
        int64_t *output;
        model_forward(input, &output);
        if ((uintptr_t)output % _Alignof(int64_t) != 0) return 1;
        if (output[0] != 0 || output[1] != 2 || output[2] != 7) return 2;
        """,
    )


@pytest.mark.parametrize(
    "kernel,stride,dilation,padding,in_bounds",
    [
        ([1, 1], [1, 1], [1, 1], [0, 0, 0, 0], True),
        ([2, 2], [2, 2], [2, 2], [0, 0, 0, 0], True),
        ([2, 2], [2, 2], [2, 2], [0, 0, 0, 1], True),
        ([2, 2], [2, 2], [2, 2], [0, 0, 1, 1], False),
        ([2, 2], [2, 2], [2, 2], [1, 1, 0, 0], False),
    ],
)
def test_generated_conv_bounds(tmp_path, kernel, stride, dilation, padding, in_bounds):
    shape = (1, 2, 6, 5)
    options = dict(stride_dims=stride, dilation_dims=dilation, name="conv")
    conv = (
        ai.PaddedConv2D(2, 1, kernel, padding_dims=padding, **options)
        if any(padding)
        else ai.Conv2D(2, 1, kernel, **options)
    )
    scheduler = _scheduler(
        [conv], list(shape), backend=aidge_export_acetone.ExportLibAcetone._name
    )
    weights = np.arange(1, 2 * math.prod(kernel) + 1, dtype=np.float32)
    weights = weights.reshape(1, 2, *kernel)
    bias = np.array([3], dtype=np.float32)
    for port, values in zip(conv.inputs()[1:], (weights, bias)):
        port.node.get_operator().get_output(0).copy_from(ai.Tensor(values))

    x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    y_shape = conv.get_operator().get_output(0).dims
    padded = np.pad(x, ((0, 0), (0, 0), (padding[0], padding[2]), (padding[1], padding[3])))
    expected = [
        int(bias[0] + np.sum(
            weights * padded[
                :, :,
                h * stride[0] : h * stride[0] + kernel[0] * dilation[0] : dilation[0],
                w * stride[1] : w * stride[1] + kernel[1] * dilation[1] : dilation[1],
            ]
        ))
        for h in range(y_shape[-2])
        for w in range(y_shape[-1])
    ]
    forward = _run_generated_c(
        scheduler, tmp_path,
        f"""
        const float input[] = {{{", ".join(str(int(v)) for v in x.flat)}}};
        const float expected[] = {{{", ".join(map(str, expected))}}};
        float *output;
        model_forward(input, &output);
        for (int i = 0; i < {len(expected)}; ++i)
            if (output[i] != expected[i]) return 1;
        """,
    )
    assert ("Inner-loop bounds checks are omitted" in forward) == in_bounds
    assert ("All windows are in bounds" in forward) == in_bounds
    assert ("if (ii" in forward) != in_bounds
