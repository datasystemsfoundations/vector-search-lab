"""
Vector Index Visualizer — renders ANN search strategies, HNSW layers,
IVF partitions, DiskANN/SPFresh architecture using graphviz.
"""

from __future__ import annotations
import subprocess
import shutil
import os
import math
from typing import Optional


def _render_dot(dot_src: str, filename: str, output_dir: str, fmt: str = "png") -> str:
    dot_path = os.path.join(output_dir, f"{filename}.dot")
    img_path = os.path.join(output_dir, f"{filename}.{fmt}")
    with open(dot_path, "w") as f:
        f.write(dot_src)
    if shutil.which("dot"):
        subprocess.run(["dot", f"-T{fmt}", dot_path, "-o", img_path],
                       check=True, capture_output=True)
        return img_path
    return dot_path


def render_brute_force_vs_ann(
    n_points: int = 1000,
    k: int = 5,
    filename: str = "brute_vs_ann",
    output_dir: str = ".",
) -> str:
    """Render brute-force vs ANN search comparison."""
    dot = ['digraph BruteVsANN {']
    dot.append('    rankdir=TB;')
    dot.append('    node [fontname="Courier", fontsize=10];')
    dot.append('    labelloc="t"; label="Exact kNN vs Approximate Nearest Neighbor"; '
               'fontsize=13; fontname="Helvetica Bold";')

    dot.append('    subgraph cluster_brute {')
    dot.append('        label="Brute Force (exact kNN)"; style=rounded; color=red; fontsize=11;')
    dot.append(f'        bf_scan [shape=box, style=filled, fillcolor=salmon, '
               f'label="Compute distance to\\nALL {n_points:,} vectors"];')
    dot.append(f'        bf_sort [shape=box, style=filled, fillcolor=salmon, '
               f'label="Sort by distance\\nReturn top-{k}"];')
    dot.append(f'        bf_cost [shape=plaintext, label="Cost: O(N × d)\\n'
               f'Exact but slow\\nN={n_points:,}, d=dimensions"];')
    dot.append('        bf_scan -> bf_sort;')
    dot.append('    }')

    dot.append('    subgraph cluster_ann {')
    dot.append('        label="ANN (approximate)"; style=rounded; color=blue; fontsize=11;')
    dot.append(f'        ann_nav [shape=box, style=filled, fillcolor=lightblue, '
               f'label="Navigate index\\nto candidate region"];')
    dot.append(f'        ann_check [shape=box, style=filled, fillcolor=lightblue, '
               f'label="Check ~100-500\\ncandidates only"];')
    dot.append(f'        ann_return [shape=box, style=filled, fillcolor=lightblue, '
               f'label="Return top-{k}\\n(~95-99% recall)"];')
    dot.append(f'        ann_cost [shape=plaintext, label="Cost: O(log N × d)\\n'
               f'Approximate but fast\\nTrade accuracy for speed"];')
    dot.append('        ann_nav -> ann_check -> ann_return;')
    dot.append('    }')

    dot.append('}')
    return _render_dot("\n".join(dot), filename, output_dir)


def render_hnsw(
    layers: list[list[str]],  # bottom to top, each layer is list of node labels
    search_path: Optional[list[tuple[int, str]]] = None,  # [(layer, node)]
    filename: str = "hnsw",
    output_dir: str = ".",
    title: str = "HNSW: Hierarchical Navigable Small World",
) -> str:
    """Render HNSW multi-layer graph structure."""
    dot = ['digraph HNSW {']
    dot.append('    rankdir=TB;')
    dot.append('    node [fontname="Courier", fontsize=10];')
    dot.append(f'    labelloc="t"; label="{title}"; fontsize=13; fontname="Helvetica Bold";')
    dot.append('    compound=true;')

    search_nodes = set()
    if search_path:
        search_nodes = {(layer, node) for layer, node in search_path}

    for layer_idx in range(len(layers) - 1, -1, -1):
        layer = layers[layer_idx]
        dot.append(f'    subgraph cluster_L{layer_idx} {{')
        dot.append(f'        label="Layer {layer_idx}  ({len(layer)} nodes)";')
        dot.append(f'        style=rounded; color=gray; fontsize=10;')

        for node in layer:
            is_search = (layer_idx, node) in search_nodes
            color = "salmon" if is_search else "lightblue"
            dot.append(f'        L{layer_idx}_{node} [shape=circle, style=filled, '
                       f'fillcolor="{color}", label="{node}", width=0.4];')

        # Add some edges within layer (small-world connections)
        for i in range(len(layer)):
            for j in range(i + 1, min(i + 3, len(layer))):
                dot.append(f'        L{layer_idx}_{layer[i]} -> L{layer_idx}_{layer[j]} '
                           f'[dir=none, color=gray60];')

        dot.append('    }')

    # Vertical connections between layers
    for layer_idx in range(len(layers) - 1):
        upper = layers[layer_idx + 1]
        lower = layers[layer_idx]
        for node in upper:
            if node in lower:
                dot.append(f'    L{layer_idx + 1}_{node} -> L{layer_idx}_{node} '
                           f'[style=dashed, color=blue];')

    # Search path arrows
    if search_path and len(search_path) > 1:
        for i in range(len(search_path) - 1):
            l1, n1 = search_path[i]
            l2, n2 = search_path[i + 1]
            dot.append(f'    L{l1}_{n1} -> L{l2}_{n2} '
                       f'[color=red, penwidth=2.5, label="  {i+1}"];')

    dot.append('}')
    return _render_dot("\n".join(dot), filename, output_dir)


def render_ivf(
    centroids: list[str],
    query_centroid: Optional[int] = None,
    filename: str = "ivf",
    output_dir: str = ".",
    title: str = "IVF: Inverted File Index",
) -> str:
    """Render IVF partitioned search."""
    dot = ['digraph IVF {']
    dot.append('    rankdir=TB;')
    dot.append('    node [fontname="Courier", fontsize=10];')
    dot.append(f'    labelloc="t"; label="{title}"; fontsize=13; fontname="Helvetica Bold";')

    dot.append('    query [shape=diamond, style=filled, fillcolor=lightyellow, '
               'label="Query\\nvector"];')

    for i, c in enumerate(centroids):
        is_target = i == query_centroid
        color = "salmon" if is_target else "lightblue"
        dot.append(f'    c{i} [shape=box, style=filled, fillcolor="{color}", '
                   f'label="Partition {i}\\ncentroid: {c}\\n~N/K vectors"];')
        edge_style = "bold" if is_target else "dashed"
        edge_color = "red" if is_target else "gray"
        dot.append(f'    query -> c{i} [style={edge_style}, color={edge_color}];')

    dot.append(f'    note [shape=plaintext, label='
               f'"1. Find nearest centroid(s) to query\\n'
               f'2. Search ONLY within those partition(s)\\n'
               f'3. Skip all other partitions\\n'
               f'\\nCost: O(K) + O(N/K × d)\\nwhere K=partitions"];')

    dot.append('}')
    return _render_dot("\n".join(dot), filename, output_dir)


def render_diskann_spfresh(
    filename: str = "diskann_spfresh",
    output_dir: str = ".",
) -> str:
    """Render DiskANN / SPFresh architecture."""
    dot = ['digraph DiskANN {']
    dot.append('    rankdir=TB;')
    dot.append('    node [fontname="Courier", fontsize=9];')
    dot.append('    labelloc="t"; label="DiskANN / SPFresh Architecture"; '
               'fontsize=13; fontname="Helvetica Bold";')

    # Memory tier
    dot.append('    subgraph cluster_mem {')
    dot.append('        label="In Memory"; style=rounded; color=blue; fontsize=11;')
    dot.append('        compressed [shape=box, style=filled, fillcolor=lightblue, '
               'label="Compressed vectors\\n(PQ-encoded)\\nFits in RAM"];')
    dot.append('        nav_graph [shape=box, style=filled, fillcolor=lightblue, '
               'label="Navigation graph\\n(Vamana graph)\\ngreedy search entry"];')
    dot.append('    }')

    # Disk tier
    dot.append('    subgraph cluster_disk {')
    dot.append('        label="On Disk (SSD)"; style=rounded; color=red; fontsize=11;')
    dot.append('        full_vecs [shape=box, style=filled, fillcolor=lightyellow, '
               'label="Full-precision vectors\\n(too large for RAM)"];')
    dot.append('        graph_disk [shape=box, style=filled, fillcolor=lightyellow, '
               'label="Full graph edges\\n(neighbor lists)"];')
    dot.append('    }')

    # SPFresh additions
    dot.append('    subgraph cluster_spfresh {')
    dot.append('        label="SPFresh: Streaming Updates"; style=rounded; color=darkgreen; fontsize=11;')
    dot.append('        lsmt [shape=box, style=filled, fillcolor=lightgreen, '
               'label="LSM-tree style\\ninsert buffer\\n(new vectors)"];')
    dot.append('        merge [shape=box, style=filled, fillcolor=lightgreen, '
               'label="Background merge\\ninto main index\\n(graph re-stitching)"];')
    dot.append('        delete [shape=box, style=filled, fillcolor=lightgreen, '
               'label="Lazy deletes\\n(tombstone bitmap)\\ncompact on merge"];')
    dot.append('    }')

    # Search flow
    dot.append('    query [shape=diamond, style=filled, fillcolor=salmon, '
               'label="Query"];')
    dot.append('    query -> compressed [label="  1. PQ distance\\n  (coarse filter)"];')
    dot.append('    compressed -> nav_graph [label="  2. greedy walk"];')
    dot.append('    nav_graph -> full_vecs [label="  3. rerank with\\n  full vectors"];')

    # Update flow
    dot.append('    update [shape=diamond, style=filled, fillcolor=orange, '
               'label="Insert/\\nDelete"];')
    dot.append('    update -> lsmt [label="  buffer"];')
    dot.append('    lsmt -> merge [label="  async"];')
    dot.append('    merge -> nav_graph [label="  re-stitch"];')
    dot.append('    delete -> merge;')

    dot.append('}')
    return _render_dot("\n".join(dot), filename, output_dir)


def render_ann_comparison(
    filename: str = "ann_comparison",
    output_dir: str = ".",
) -> str:
    """Render side-by-side comparison of ANN strategies."""
    dot = ['digraph ANNComparison {']
    dot.append('    rankdir=TB;')
    dot.append('    node [fontname="Courier", fontsize=9];')
    dot.append('    labelloc="t"; label="ANN Index Strategies Compared"; '
               'fontsize=13; fontname="Helvetica Bold";')

    strategies = [
        ("IVF (Partitioning)", "blue",
         ["Cluster vectors into\\nK partitions (k-means)",
          "Query: find nearest\\ncentroid, search partition",
          "Simple, scalable\\nLow memory"],
         "O(K + N/K·d)"),
        ("HNSW (Graph)", "green",
         ["Multi-layer proximity\\ngraph (skip-list style)",
          "Query: greedy walk\\nfrom top layer down",
          "Best recall/speed\\nHigh memory"],
         "O(log N · d)"),
        ("DiskANN/SPFresh", "red",
         ["Vamana graph on SSD\\n+ PQ in RAM",
          "Query: PQ filter in RAM\\nthen rerank from disk",
          "Billion-scale\\nStreaming updates"],
         "O(log N · d) + disk"),
    ]

    for i, (name, color, steps, cost) in enumerate(strategies):
        dot.append(f'    subgraph cluster_{i} {{')
        dot.append(f'        label="{name}\\n{cost}"; style=rounded; color={color}; fontsize=10;')
        for j, step in enumerate(steps):
            dot.append(f'        s{i}_{j} [shape=box, style=filled, '
                       f'fillcolor="{color}30", label="{step}"];')
            if j > 0:
                dot.append(f'        s{i}_{j-1} -> s{i}_{j};')
        dot.append('    }')

    dot.append('}')
    return _render_dot("\n".join(dot), filename, output_dir)
