"""Enumerate a retained CUDA graph without replaying it or enabling CUPTI."""

from collections import Counter

from cuda.bindings import driver


def checked(result):
    status, *outputs = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA graph query failed with {status}")
    return outputs


def inventory(graph):
    handle = driver.CUgraph(graph.raw_cuda_graph())
    _, size = checked(driver.cuGraphGetNodes(handle))
    nodes, returned = checked(driver.cuGraphGetNodes(handle, size))
    if returned != size:
        raise RuntimeError("CUDA graph node count changed during inspection")
    kinds = Counter()
    kernels = Counter()
    names = {}
    for node in nodes:
        (kind,) = checked(driver.cuGraphNodeGetType(node))
        kinds[kind.name] += 1
        if kind == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            (params,) = checked(driver.cuGraphKernelNodeGetParams(node))
            key = int(params.func)
            if key not in names:
                (symbol,) = checked(driver.cuFuncGetName(params.func))
                names[key] = symbol.decode()
            kernels[names[key]] += 1
    return {
        "nodes": size,
        "node_types": dict(kinds.most_common()),
        "kernel_symbols": dict(kernels.most_common()),
    }
