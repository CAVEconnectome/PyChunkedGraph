# pylint: disable=invalid-name, missing-docstring, bare-except, unidiomatic-typecheck

import numpy as np


def print_node(cg, node: np.uint64, indent: int = 0, stop_layer: int = 2) -> None:
    children = cg.get_children(node)
    print(f"{' ' * indent}{node}[{len(children)}]")
    if cg.get_chunk_layer(node) <= stop_layer:
        return
    for child in children:
        print_node(cg, child, indent=indent + 4, stop_layer=stop_layer)


def sanity_check(cg, new_roots, operation_id):
    """
    Check for duplicates in hierarchy, useful for debugging.
    """
    # print(f"{len(new_roots)} new ids from {operation_id}")
    l2c_d = {}
    for new_root in new_roots:
        l2c_d[new_root] = cg.get_l2children([new_root])
    success = True
    for k, v in l2c_d.items():
        success = success and (len(v) == np.unique(v).size)
        # print(f"{k}: {np.unique(v).size}, {len(v)}")
    if not success:
        raise RuntimeError(f"{operation_id}: some ids are not valid.")


def sanity_check_single(cg, node, operation_id):
    v = cg.get_l2children([node])
    msg = f"invalid node {node}:"
    msg += f" found {len(v)} l2 ids, must be {np.unique(v).size}"
    assert np.unique(v).size == len(v), f"{msg}, from {operation_id}."
    return v
