# FCREFSU-torch

A PyTorch implementation of FCREFSU: Federated Clustering Recommendation with Error-Feedback-enhanced Sparse Upload. 

## Overview
- Error-Feedback–enhanced Sparse Upload (EFSU)
- Clustering-then-Graph aggregation

## Environment
- Python 3.9+
- PyTorch >= 1.12

## Data
- Place dataset files under `FCREFSU-torch/data/<dataset>/ratings.dat`.
- Supported datasets (see paper): MovieLens-100K/1M, LastFM-2K, HetRec2011-ML-2K.

## Quick Start
Train on MovieLens-100K with defaults:

```bash
python train.py --dataset 100k --num_round 100
  --n_clusters 5 --clients_sample_ratio 1.0 --mp_layers 1 
```

Key options:
- `--topk_ratio`, `--disable_ef21`
- `--fast_clustering_frequency`, `--standard_clustering_frequency`

## Metrics 
- HR@10 and NDCG@10 are computed during evaluation.


## Citation
If this code is helpful, please cite the FCREFSU paper.
