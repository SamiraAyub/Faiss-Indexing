# FAISS Similarity Search — Benchmarking & Analysis

- benchmarking study of five FAISS index types for approximate nearest neighbour (ANN) search
- evaluated on the **SIFT1M** dataset at two scales: **100K** and **1M** vectors.

---

## Overview

This notebook implements, benchmarks, and visualises multiple FAISS indexing strategies. It also measures the trade-offs between search speed, recall accuracy, memory usage, and build time. Furthermore, it includes hyperparameter tuning for the two most practical approximate indexes.

**Dataset:** [SIFT1M](http://ann-benchmarks.com/sift-128-euclidean.hdf5) — 1 million 128-dimensional SIFT descriptors (L2-normalised before indexing).

---

## Index Methods Compared

| Index | Type | Description |
|---|---|---|
| `IndexFlatL2` | Exact | Brute-force L2 search — perfect recall baseline |
| `IndexIVFFlat` | Approximate | Inverted file index with flat quantiser |
| `IndexIVFPQ` | Approximate | IVF with Product Quantisation for compression |
| `IndexHNSWFlat` | Approximate | Hierarchical Navigable Small World graph |
| `IndexLSH` | Approximate | Locality-Sensitive Hashing (bonus method) |

---

## Metrics Evaluated

- **Build Time (s)** — time to train and add all vectors
- **Average Query Latency (ms)** — mean per-query search time over 500 queries
- **Recall@10** — fraction of true top-10 neighbours correctly retrieved
- **Memory Usage (MB)** — approximate index memory footprint

---

## Hyperparameter Tuning

Two sweep experiments are included:

- **IVFFlat — `nprobe` sweep** (`[1, 4, 8, 16, 32, 64, 128]`): shows the latency–recall trade-off as more Voronoi cells are probed at query time.
- **HNSW — `efSearch` sweep** (`[8, 16, 32, 64, 128, 256]`): shows how the beam width at search time controls the speed–accuracy balance.

---

## Visualisations Produced

| File | Description |
|---|---|
| `fig1_build_time.png` | Horizontal bar chart of index build times |
| `fig2_query_latency.png` | Grouped bar chart (log scale) of query latency |
| `fig3_recall.png` | Recall@10 bar chart with colour-coded quality tiers |
| `fig4_memory.png` | Memory footprint comparison |
| `fig5_recall_vs_latency.png` | Scatter plot of recall vs latency trade-off |
| `fig6_scalability.png` | Line chart showing how each metric scales 100K → 1M |
| `fig7_hyperparameter.png` | Dual-axis tuning curves for nprobe and efSearch |
| `fig8_heatmap.png` | Normalised performance heatmap across all metrics |

---

## Requirements

```bash
pip install faiss-cpu numpy pandas matplotlib seaborn h5py requests
```

> Use `faiss-gpu` instead of `faiss-cpu` if a CUDA-capable GPU is available for significantly faster build and search times on large datasets.

---

## Usage

1. **Open** `faiss_implementation.ipynb` in Jupyter or Google Colab.
2. **Run all cells in order.** The dataset (~500 MB) is downloaded automatically on first run.
3. Results are printed inline and saved as PNG figures in the working directory.

---

## Notebook Structure

```
1. Install Dependencies
2. Import Libraries
3. Download SIFT1M Dataset
4. Load & Parse Vectors (L2 normalisation)
5. Create Dataset Subsets (100K, 1M)
6. Helper Functions (build, benchmark, recall)
7. Run All Indexes — 100K
8. Run All Indexes — 1M
9. Summary Tables
10. Hyperparameter Tuning (nprobe sweep)
11. Hyperparameter Tuning (efSearch sweep)
12. Visualisations (8 figures)
13. Final Summary & Key Findings
```

---

## Key Configuration

| Parameter | Value | Notes |
|---|---|---|
| Dimension `d` | 128 | SIFT descriptor size |
| Top-k `k` | 10 | Neighbours retrieved per query |
| Eval queries | 500 | Subset of 10K test vectors |
| IVFFlat `nlist` | 256 / 1024 | 100K / 1M respectively |
| IVFPQ `M` | 16 | Sub-quantisers (128 must be divisible by M) |
| IVFPQ `nbits` | 8 | Bits per sub-quantiser |
| HNSW `M` | 32 | Graph connectivity parameter |
| HNSW `efConstruction` | 200 | Build-time search depth |
| LSH `nbits` | 256 | 2× dimension |

---

## Expected Results (Summary)

- **FlatL2** achieves perfect Recall@10 (1.0) but is the slowest at query time and scales linearly.
- **HNSW** offers the best recall among approximate methods with very low latency, at the cost of higher memory and build time.
- **IVFPQ** provides the best compression (smallest memory footprint) with reasonable recall.
- **IVFFlat** balances speed and recall well; `nprobe` tuning gives direct control over the trade-off.
- **LSH** is the weakest performer in recall, though it is fast to build.
