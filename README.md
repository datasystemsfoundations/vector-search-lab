# Vector Indexes & ANN Search: Forensic Exploration

Hands-on lab exploring Approximate Nearest Neighbor (ANN) search — the data structure powering embedding-based search, recommendations, and RAG pipelines. Builds IVF and HNSW indexes from scratch, demonstrates Product Quantization compression, and covers DiskANN/SPFresh architecture for billion-scale deployments with streaming updates.

## Files

| File | Purpose |
|------|---------|
| `setup.sh` | Installs all dependencies (one-time) |
| `lab_vector.ipynb` | The lab notebook — run this |
| `vector_viz.py` | Graphviz visualizer for HNSW layers, IVF partitions, DiskANN architecture |
| `.gitignore` | Keeps generated files out of the repo |

All generated artifacts (images) are written to `_output/` at runtime.

## Setup

```bash
# 1. Install dependencies
bash setup.sh

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Open the lab
jupyter notebook lab_vector.ipynb
```

## Prerequisites

- Python 3.10+
- macOS or Linux
