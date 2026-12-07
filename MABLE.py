"""MABLE: MultimodAl Bin-Level sEgmentation for Visium HD.

Reconstructs single cells from Visium HD 2 um bins and the matched H&E image:

    Step 1  StarDist nucleus segmentation and bin-to-nucleus spatial join
    Step 2  barcode classification by distance to the nearest nucleus
    Step 3  neighbourhood smoothing of expression (parallel, patch-wise)
    Step 4  background (tissue-free) bin removal and image patch extraction
    Step 5  joint expression + image autoencoder: in-cell / out-of-cell calls
    Step 6  assignment of in-cell bins to nearby nuclei
    Step 7  recovery of nucleus-invisible cells

Example:

    python AllinOne_v2.py \\
        --base_dir /path/to/run --output_dir /path/to/run/output \\
        --input_h5 square_002um/filtered_feature_bc_matrix.h5 \\
        --json_path square_002um/spatial/scalefactors_json.json \\
        --parquet_path square_002um/spatial/tissue_positions.parquet \\
        --image_path tissue_image.btf --n_core 8

Run with --help for all options. Steps 1-6 are cached under
<base_dir>/patch/step_results/, so an interrupted run resumes where it stopped.
"""
import os
import sys
import time
import copy
import pandas as pd
import numpy as np
import argparse
import pickle
import scanpy as sc
import geopandas as gpd
from scipy.spatial import KDTree, cKDTree
from scipy.sparse import csr_matrix
import json
import random
from tifffile import imread
from shapely.geometry import Polygon, Point
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from collections import deque
from tqdm import tqdm
from joblib import Parallel, delayed
import anndata as ad
import multiprocessing
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import gc


def align_group_coordinates(coordinates, group_ids, ordered_ids):
    """Average coordinates per group and return rows in ``ordered_ids`` order."""
    coords = coordinates.copy() if isinstance(coordinates, pd.DataFrame) else pd.DataFrame(coordinates)
    ids = np.asarray(group_ids, dtype=object)
    ordered = pd.Index(np.asarray(ordered_ids, dtype=object))

    if ids.ndim != 1:
        raise ValueError("group_ids must be one-dimensional")
    if coords.shape[0] != ids.size:
        raise ValueError(
            "coordinate/group ID length mismatch: "
            f"{coords.shape[0]} coordinates versus {ids.size} IDs"
        )
    if pd.isna(ids).any():
        raise ValueError("group_ids contains missing values")
    if pd.isna(ordered.to_numpy(dtype=object)).any():
        raise ValueError("ordered_ids contains missing values")
    if not ordered.is_unique:
        duplicated = ordered[ordered.duplicated(keep=False)].unique()[:5]
        raise ValueError(f"ordered_ids contains duplicates, for example: {duplicated.tolist()}")

    numeric = coords.apply(pd.to_numeric, errors='coerce')
    values = numeric.to_numpy(dtype=np.float64)
    if values.size and not np.isfinite(values).all():
        bad_rows = np.flatnonzero(~np.isfinite(values).all(axis=1))[:5].tolist()
        raise ValueError(f"coordinates contains missing/non-numeric values at rows: {bad_rows}")
    if ordered.empty:
        if ids.size:
            raise ValueError("group_ids is non-empty but ordered_ids is empty")
        return pd.DataFrame(index=ordered, columns=coords.columns, dtype=np.float64)

    id_to_row = pd.Series(np.arange(len(ordered), dtype=np.int64), index=ordered)
    codes = id_to_row.reindex(pd.Index(ids)).to_numpy()
    unknown = pd.isna(codes)
    if unknown.any():
        unknown_ids = pd.Index(ids[unknown]).unique()[:5]
        raise ValueError(
            "group_ids contains IDs absent from ordered_ids, for example: "
            f"{unknown_ids.tolist()}"
        )
    codes = codes.astype(np.int64, copy=False)
    counts = np.bincount(codes, minlength=len(ordered))
    missing = counts == 0
    if missing.any():
        raise ValueError(
            "ordered_ids contains IDs absent from group_ids, for example: "
            f"{ordered[missing][:5].tolist()}"
        )

    sums = np.zeros((len(ordered), values.shape[1]), dtype=np.float64)
    np.add.at(sums, codes, values)
    means = sums / counts[:, None]
    return pd.DataFrame(means, index=ordered, columns=coords.columns)


def grouped_any(group_indices, values, size):
    """Boolean OR reduction that is correct when group indices repeat."""
    if not isinstance(size, (int, np.integer)) or size < 0:
        raise ValueError("size must be a non-negative integer")
    groups = np.asarray(group_indices)
    flags = np.asarray(values, dtype=bool)
    if groups.ndim != 1 or flags.ndim != 1:
        raise ValueError("group_indices and values must be one-dimensional")
    if groups.size != flags.size:
        raise ValueError(
            "group_indices/values length mismatch: "
            f"{groups.size} versus {flags.size}"
        )
    if not np.issubdtype(groups.dtype, np.integer):
        raise TypeError("group_indices must contain integers")
    if groups.size and ((groups < 0).any() or (groups >= size).any()):
        raise IndexError("group_indices contains a value outside [0, size)")

    result = np.zeros(int(size), dtype=bool)
    if groups.size:
        np.logical_or.at(result, groups.astype(np.intp, copy=False), flags)
    return result


def majority_fill_labels(grid, valid_mask=None, rounds=1):
    """Fill only zero-valued holes; never overwrite an existing label.

    A hole is filled when all four orthogonal neighbors share one non-zero
    label, or when at least six of its eight neighbors share one non-zero
    label. Updates are synchronous within each round.
    """
    labels = np.asarray(grid)
    if labels.ndim != 2:
        raise ValueError("grid must be a two-dimensional array")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError("grid labels must be integers")
    if (labels < 0).any():
        raise ValueError("grid labels must be non-negative; zero is reserved for holes")
    if not isinstance(rounds, (int, np.integer)) or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")

    if valid_mask is None:
        valid = np.ones(labels.shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != labels.shape:
            raise ValueError("valid_mask must have the same shape as grid")

    filled = labels.copy()
    # Invalid grid locations represent coordinates where no bin exists.  They
    # are neither fill targets nor voting neighbors, even if a caller supplied
    # a non-zero placeholder there.
    filled[~valid] = 0
    height, width = filled.shape
    neighbor_offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]
    chunk_size = 250_000

    for _ in range(int(rounds)):
        candidate_rows, candidate_cols = np.nonzero(valid & (filled == 0))
        if candidate_rows.size == 0:
            break
        updated = filled.copy()
        changed = False

        for start in range(0, candidate_rows.size, chunk_size):
            end = min(start + chunk_size, candidate_rows.size)
            rows = candidate_rows[start:end]
            cols = candidate_cols[start:end]
            neighbors = np.zeros((8, end - start), dtype=filled.dtype)

            for slot, (dr, dc) in enumerate(neighbor_offsets):
                nr = rows + dr
                nc = cols + dc
                inside = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
                if inside.any():
                    inside_idx = np.flatnonzero(inside)
                    nr_inside = nr[inside]
                    nc_inside = nc[inside]
                    neighbor_valid = valid[nr_inside, nc_inside]
                    if neighbor_valid.any():
                        take = inside_idx[neighbor_valid]
                        neighbors[slot, take] = filled[nr[take], nc[take]]

            sorted_neighbors = np.sort(neighbors, axis=0)
            has_six = (
                ((sorted_neighbors[0] == sorted_neighbors[5]) & (sorted_neighbors[0] > 0))
                | ((sorted_neighbors[1] == sorted_neighbors[6]) & (sorted_neighbors[1] > 0))
                | ((sorted_neighbors[2] == sorted_neighbors[7]) & (sorted_neighbors[2] > 0))
            )
            chosen = np.zeros(end - start, dtype=filled.dtype)
            chosen[has_six] = sorted_neighbors[3, has_six]

            orthogonal = neighbors[:4]
            all_four = (
                (orthogonal[0] == orthogonal[1])
                & (orthogonal[1] == orthogonal[2])
                & (orthogonal[2] == orthogonal[3])
                & (orthogonal[0] > 0)
            )
            chosen[all_four] = orthogonal[0, all_four]
            use = chosen > 0
            if use.any():
                updated[rows[use], cols[use]] = chosen[use]
                changed = True

        filled = updated
        if not changed:
            break

    return filled


def attach_tissue_positions(adata, positions_df):
    """Attach 10x tissue positions without changing AnnData row order.

    ``adata.X`` is positional, so replacing ``adata.obs`` with an unchecked
    merge result can silently associate expression rows with the wrong
    barcodes.  Position files may legitimately contain extra barcodes, but
    every AnnData barcode must have exactly one matching position row.
    """
    required_columns = {
        'barcode',
        'array_row',
        'array_col',
        'pxl_row_in_fullres',
        'pxl_col_in_fullres',
    }
    missing_columns = sorted(required_columns.difference(positions_df.columns))
    if missing_columns:
        raise ValueError(
            "tissue positions file is missing required columns: "
            f"{missing_columns}"
        )

    original_obs_names = adata.obs_names.copy()
    adata_barcodes = pd.Index(original_obs_names.astype(str), name='barcode')
    if not adata_barcodes.is_unique:
        duplicated = adata_barcodes[adata_barcodes.duplicated(keep=False)].unique()[:5]
        raise ValueError(
            "input expression matrix contains duplicate barcodes, for example: "
            f"{duplicated.tolist()}"
        )

    positions = positions_df.copy()
    if positions['barcode'].isna().any():
        raise ValueError(
            "tissue positions file contains "
            f"{int(positions['barcode'].isna().sum())} missing barcodes"
        )
    positions['barcode'] = positions['barcode'].astype(str)
    duplicated_mask = positions['barcode'].duplicated(keep=False)
    if duplicated_mask.any():
        duplicated = positions.loc[duplicated_mask, 'barcode'].unique()[:5]
        raise ValueError(
            "tissue positions file contains duplicate barcodes, for example: "
            f"{duplicated.tolist()}"
        )
    positions = positions.set_index('barcode', verify_integrity=True)

    missing_barcodes = adata_barcodes.difference(positions.index, sort=False)
    if len(missing_barcodes):
        raise ValueError(
            f"tissue positions file is missing {len(missing_barcodes)} expression barcodes, "
            f"for example: {missing_barcodes[:5].tolist()}"
        )

    aligned_positions = positions.reindex(adata_barcodes)
    if not aligned_positions.index.equals(adata_barcodes):
        raise RuntimeError("failed to align tissue positions to AnnData barcode order")
    coordinate_columns = [
        'array_row',
        'array_col',
        'pxl_row_in_fullres',
        'pxl_col_in_fullres',
    ]
    for column in coordinate_columns:
        numeric = pd.to_numeric(aligned_positions[column], errors='coerce')
        bad = ~np.isfinite(numeric.to_numpy(dtype=np.float64))
        if bad.any():
            bad_barcodes = aligned_positions.index[bad][:5].tolist()
            raise ValueError(
                f"tissue positions column {column!r} contains {int(bad.sum())} "
                f"missing/non-numeric values for expression barcodes, for example: "
                f"{bad_barcodes}"
            )
        aligned_positions[column] = numeric
    overlapping_columns = adata.obs.columns.intersection(aligned_positions.columns)
    if len(overlapping_columns):
        raise ValueError(
            "tissue positions columns conflict with existing adata.obs columns: "
            f"{overlapping_columns.tolist()}"
        )
    if 'index' in aligned_positions.columns or 'index' in adata.obs.columns:
        raise ValueError("reserved adata.obs column 'index' already exists")

    # Assign raw arrays in the explicitly reindexed order.  This leaves both
    # adata.X and adata.obs_names untouched and avoids pandas merge reordering.
    for column in aligned_positions.columns:
        adata.obs[column] = aligned_positions[column].to_numpy(copy=False)
    adata.obs['index'] = adata_barcodes.to_numpy(copy=False)

    if not adata.obs_names.equals(original_obs_names):
        raise RuntimeError("attaching tissue positions changed AnnData barcode order")
    if not np.array_equal(adata.obs['index'].to_numpy(), adata_barcodes.to_numpy()):
        raise RuntimeError("tissue positions are not aligned to AnnData barcode order")
    return adata


def safe_int_coords(obs_or_df, tag, col_row='array_row', col_col='array_col'):
    """安全提取整数网格坐标 (array_row/array_col)。

    直接 .to_numpy().astype(np.int64) 有两个隐患:
      1) 若坐标列含 NaN, astype(int64) 不报错而是静默生成错误的巨大负数坐标(比崩溃更危险);
      2) 空数据时 .min()/.max() 抛出难懂的 "zero-size array" 错误。
    这里在转 int 之前先做有限性检查, 命中即抛出清晰错误。
    返回 (row_int64, col_int64) 两个一维数组。
    """
    r = pd.to_numeric(obs_or_df[col_row], errors='coerce').to_numpy(np.float64)
    c = pd.to_numeric(obs_or_df[col_col], errors='coerce').to_numpy(np.float64)
    if r.size == 0:
        raise ValueError(f"{tag}: no bins (empty coordinate array); cannot build the bin grid.")
    bad = ~(np.isfinite(r) & np.isfinite(c))
    if bad.any():
        raise ValueError(f"{tag}: {col_row}/{col_col} contain {int(bad.sum())} NaN/non-finite values; "
                         f"check the bin coordinates in the tissue positions file.")
    return r.astype(np.int64), c.astype(np.int64)


def process_patch(patch_file, buffer_file, weight_list, output_file):
    patch_adata = sc.read_h5ad(patch_file)
    buffer_adata = sc.read_h5ad(buffer_file)
    buffer_X = buffer_adata.X.tocsr().astype(np.float32)
    _br, _bc = safe_int_coords(buffer_adata.obs, "process_patch(buffer)")
    _pr, _pc = safe_int_coords(patch_adata.obs,  "process_patch(patch)")
    buffer_coords = np.stack([_br, _bc], axis=1)
    patch_coords  = np.stack([_pr, _pc], axis=1)
    P, B = patch_coords.shape[0], buffer_X.shape[0]
    w_arr = np.asarray(weight_list, dtype=np.float32)

    # 半径与 query_ball_point 完全一致:radii[m]=sqrt(2*m^2)+0.01;shell m = within r_m \ within r_{m-1}
    radii = [np.sqrt(j**2 * 2) + 0.01 for j in range(len(weight_list))]
    max_r = int(np.ceil(radii[-1]))
    cand = np.array([(dx, dy) for dx in range(-max_r, max_r+1) for dy in range(-max_r, max_r+1)])
    cand_d = np.sqrt((cand.astype(np.float64)**2).sum(1))
    shell_offsets, prev = {}, -1.0
    for m, rad in enumerate(radii):
        shell_offsets[m] = cand[(cand_d <= rad) & (cand_d > prev)]
        prev = rad

    # buffer 坐标 -> buffer 行号 的网格
    br0, bc0 = int(buffer_coords[:,0].min()), int(buffer_coords[:,1].min())
    BH = int(buffer_coords[:,0].max()) - br0 + 1
    BW = int(buffer_coords[:,1].max()) - bc0 + 1
    buf_idx = np.full((BH, BW), -1, dtype=np.int64)
    buf_idx[buffer_coords[:,0]-br0, buffer_coords[:,1]-bc0] = np.arange(B)

    pgr = patch_coords[:,0] - br0          # patch bin 在 buffer 网格中的位置(patch ⊆ buffer)
    pgc = patch_coords[:,1] - bc0

    def gather(dr, dc):                    # 每个 patch bin 在偏移 (dr,dc) 处的 buffer 行号,-1=不存在
        rr, cc = pgr + dr, pgc + dc
        ok = (rr >= 0) & (rr < BH) & (cc >= 0) & (cc < BW)
        j = np.full(P, -1, dtype=np.int64)
        j[ok] = buf_idx[rr[ok], cc[ok]]
        return j

    # 先数每个 bin 各 shell 实际存在的邻居数,再建边
    counts = {m: np.zeros(P, dtype=np.int32) for m in shell_offsets}
    ei, ej, em = [], [], []
    for m, offs in shell_offsets.items():
        for dr, dc in offs:
            j = gather(int(dr), int(dc))
            present = j >= 0
            counts[m] += present
            idx = np.nonzero(present)[0]
            ei.append(idx); ej.append(j[idx]); em.append(np.full(idx.size, m, dtype=np.int16))
    ei = np.concatenate(ei); ej = np.concatenate(ej); em = np.concatenate(em)

    # 边权 = w[m] / (该 bin 在 shell m 的存在邻居数);present 保证分母>=1
    denom = np.empty(ei.size, dtype=np.float32)
    for m in shell_offsets:
        sel = em == m
        denom[sel] = counts[m][ei[sel]]
    edge_w = w_arr[em] / denom

    W = coo_matrix((edge_w, (ei, ej)), shape=(P, B)).tocsr()
    patch_result = W @ buffer_X            # (P×B)@(B×G) -> P×G 稀疏
    patch_adata.layers["smooth"] = csr_matrix(patch_result)
    patch_adata.write_h5ad(output_file)


def prepare_patch_file(adata, grid_size, patch_dir, max_radius):
    df = adata.obs
    row_min, row_max = df['array_row'].min(), df['array_row'].max()
    col_min, col_max = df['array_col'].min(), df['array_col'].max()
    row_bins = list(np.arange(row_min, row_max + 1, grid_size))
    col_bins = list(np.arange(col_min, col_max + 1, grid_size))
    if len(row_bins) >= 2:
        row_bins = row_bins[:-1] + [row_max + 1]
    else:
        row_bins = [row_min, row_max + 1]
    if len(col_bins) >= 2:
        col_bins = col_bins[:-1] + [col_max + 1]
    else:
        col_bins = [col_min, col_max + 1]
    patch_id = 0
    for row_bin_idx in range(len(row_bins)-1):
        for col_bin_idx in range(len(col_bins)-1):
            core_chunk = df[
                (df['array_row'] >= row_bins[row_bin_idx]) & (df['array_row'] <= row_bins[row_bin_idx + 1]-1) &
                (df['array_col'] >= col_bins[col_bin_idx]) & (df['array_col'] <= col_bins[col_bin_idx + 1]-1)
            ]
            core_start_row, core_end_row = row_bins[row_bin_idx], row_bins[row_bin_idx + 1]-1
            core_start_col, core_end_col = col_bins[col_bin_idx], col_bins[col_bin_idx + 1]-1
            buffer_df = df[
                (df['array_row'] >= int(core_start_row) - max_radius) & (df['array_row'] <= int(core_end_row) + max_radius) &
                (df['array_col'] >= int(core_start_col) - max_radius) & (df['array_col'] <= int(core_end_col) + max_radius)
            ]
            if core_chunk.empty:
                continue 
            adata_patch = adata[adata.obs_names.isin(core_chunk.index)].copy()
            adata_buffer = adata[adata.obs_names.isin(buffer_df.index)].copy()
            patch_file = os.path.join(patch_dir,"patch_file", f"patch_{patch_id}.h5ad")
            buffer_file = os.path.join(patch_dir,"buffer_file",f"buffer_{patch_id}.h5ad")
            adata_patch.write_h5ad(patch_file)
            adata_buffer.write_h5ad(buffer_file)
            patch_id += 1
    return patch_id


class Exp_Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()  
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),  
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(512, latent_dim)      
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(512, input_dim)
        )
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent
    

class Img_AutoEncoderModel(nn.Module):
    def __init__(self):
        super().__init__()# Encoder
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )  
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels = 16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ) 
        self.fc1 = nn.Sequential(
            nn.Linear(800, 128),  
        )  
        
        
        self.fc2 = nn.Sequential(
            nn.Linear(128, 800), 
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.conv3 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(0.2)
        ) 
        self.conv4 = nn.Sequential(
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  
            nn.BatchNorm2d(3),
            nn.Upsample(size=(21,21), mode='bilinear', align_corners=False),
            nn.Sigmoid(),
        ) 
    def forward(self, x): 
        x_enc1  = self.conv1(x) #[512,16,10,10]
        x_enc2 = self.conv2(x_enc1)  #[512,32,5,5]
        latent = torch.flatten(x_enc2, start_dim=1)  #[512,800]
        latent = self.fc1(latent)  # 压缩到 [512, 128]
        x_recon = self.fc2(latent)  # 从 128 维扩展回 [512,800]
        x_recon = x_recon.view(-1, 32, 5, 5)  # 恢复形状 [512,32,5,5]
        x_recon = self.conv3(x_recon) # 恢复形状 [512,16,10,10]
        x_recon = self.conv4(x_recon) # 恢复形状 [512,3,21,21]
        return x_recon,latent


def load_and_preprocess_data(file_path):
    with open(file_path, 'rb') as f:
        patches = pickle.load(f)
        patches = np.array(patches, dtype=np.float32)  
        patches = patches.transpose(0, 3, 1, 2)  # 调整为 [batch_size, channels, height, width]
        patches /= 255.0
        return patches


def clustering_loss_centered(z,labels):
    le = LabelEncoder()
    labels = np.array(labels)
    inner_mask = np.isin(labels, ['nucleus', 'far'])
    labels = labels[inner_mask]
    labels = le.fit_transform(labels)
    labels = torch.tensor(labels, device=z.device)
    z = z[inner_mask]
    unique_labels = torch.unique(labels)
    class_means = []
    intra_loss = 0
    std = z.std(dim=0, keepdim=True) + 1e-5
    z = z / std
    for lbl in unique_labels:
        class_mask = (labels ==lbl)
        z_class = z[class_mask]
        mean = z_class.mean(dim=0)
        class_means.append(mean)
        intra_loss += ((z_class - mean)**2).sum()
    inter_loss = 0
    n_classes = len(class_means)
    for i in range(n_classes):
        for j in range(i+1, n_classes):
            inter_loss += ((class_means[i] - class_means[j])**2).sum()
    if inter_loss == 0:
        return torch.tensor(0, device=z.device)
    return intra_loss / z.shape[0] / inter_loss


def predict_labels(z, cat):
    has_nucleus = np.any(cat == 'nucleus')
    has_far = np.any(cat == 'far')
    if not has_nucleus and not has_far:
        result = cat.copy()
        result[:] = 'far'
        return result, np.zeros(len(cat))
    if has_nucleus and not has_far:
        result = cat.copy()
        result[:] = 'nucleus'
        return result, np.ones(len(cat))
    if has_far and not has_nucleus:
        result = cat.copy()
        result[:] = 'far'
        return result, np.zeros(len(cat))
    nuc_mean = z[cat == 'nucleus'].mean(axis=0, keepdims=True)
    nuc_std = z[cat == 'nucleus'].std(axis=0, keepdims=True) + 1e-5
    far_mean = z[cat == 'far'].mean(axis=0, keepdims=True)
    far_std = z[cat == 'far'].std(axis=0, keepdims=True) + 1e-5
    nuc_score = np.linalg.norm(z - nuc_mean, axis=1) / np.linalg.norm(nuc_std)
    far_score = np.linalg.norm(z - far_mean, axis=1) / np.linalg.norm(far_std)
    sigmoid_scores = 1 / (1 + np.exp(-(far_score - nuc_score)))
    sigmoid_scores[cat == 'nucleus'] = 1.0
    pred_labels = cat.copy()
    pred_labels[sigmoid_scores >= 0.5] = 'nucleus'
    pred_labels[sigmoid_scores < 0.5] = 'far'
    return pred_labels, sigmoid_scores


class JointDataset(Dataset):
    def __init__(self, X, Y, cat):
        self.X = X
        self.Y = Y
        self.cat = np.array(cat)
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.cat[idx]


def train_joint_autoencoder_dataloader(X, Y, cat, model_x, model_y, X_new = None, Y_new = None, cat_new = None, epochs=300, lr=5e-5, batch_size=1024):
    _stratify = cat if hasattr(cat, 'shape') and len(cat.shape) == 1 else None
    if _stratify is not None:
        classes, counts = np.unique(_stratify, return_counts=True)
        n_test = max(1, int(len(X) * 0.1))
        # 任一类别少于2个样本,或测试集容不下所有类别时,关闭分层
        if counts.min() < 2 or n_test < len(classes):
            _stratify = None
    X_train, X_test, Y_train, Y_test, cat_train, cat_test = train_test_split(
        X, Y, cat, test_size=0.1, stratify=_stratify,
        random_state=args.random_seed)
    flag = 0
    lastacc = -999
    dataset = JointDataset(X_train, Y_train, cat_train)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = optim.Adam(list(model_x.parameters()) + list(model_y.parameters()), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_model_x = copy.deepcopy(model_x.state_dict())
    best_model_y = copy.deepcopy(model_y.state_dict())
    for epoch in range(epochs):
        model_x.train()
        model_y.train()
        total_loss = 0
        total_loss_recon1 = 0
        total_loss_recon2 = 0
        total_loss_cluster = 0
        for batch_X, batch_Y, batch_cat in dataloader:
            batch_X = batch_X.to(device, dtype=torch.float32)
            batch_Y = batch_Y.to(device, dtype=torch.float32)
            out_x, z_x = model_x(batch_X)
            out_y, z_y = model_y(batch_Y)
            z_x = z_x / (torch.std(z_x, dim=0).mean() + 1e-3)
            z_y = z_y / (torch.std(z_y, dim=0).mean() + 1e-3)
            z_joint = torch.cat([z_x, z_y], dim=1)
            loss_recon1 = loss_fn(out_x, batch_X) * 50
            loss_recon2 = loss_fn(out_y, batch_Y) / 1
            loss_cluster = 2 * clustering_loss_centered(z_x, batch_cat) + 1 * clustering_loss_centered(z_y, batch_cat) + 1 * clustering_loss_centered(z_joint, batch_cat)
            loss_cluster = loss_cluster / 20
            loss = loss_recon1 + loss_recon2 + loss_cluster
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_loss_recon1 += loss_recon1.item()
            total_loss_recon2 += loss_recon2.item()
            total_loss_cluster += loss_cluster.item()
            del out_x, out_y, z_x, z_y, z_joint
        if epoch % 1 == 0:
            n_sample = 2000
            n_total = X_train.shape[0]
            idx = np.random.choice(n_total, n_sample, replace=False) if n_total > n_sample else np.arange(n_total)
            X_sample = torch.tensor(X_train[idx]).to(device, dtype=torch.float32)
            Y_sample = torch.tensor(Y_train[idx]).to(device, dtype=torch.float32)
            cat_sample = np.array(cat_train)[idx]
            _, z_x = model_x(X_sample)
            _, z_y = model_y(Y_sample)
            z_x = z_x / torch.std(z_x, dim=0).mean()
            z_y = z_y / torch.std(z_y, dim=0).mean()
            z_joint = torch.cat([z_x, z_y], dim=1)
            mask = np.isin(cat_sample, ['nucleus', 'far'])
            cat_sub = np.array(cat_sample)[mask]
            pred_labels, _ = predict_labels(np.array(z_joint.cpu().detach().numpy())[mask, :], cat_sub)
            pred_labels_x, _ = predict_labels(np.array(z_x.cpu().detach().numpy())[mask, :], cat_sub)
            pred_labels_y, _ = predict_labels(np.array(z_y.cpu().detach().numpy())[mask, :], cat_sub)
            accuracy = accuracy_x = accuracy_y = 0.5
            if len(np.unique(cat_sub)) > 1:
                accuracy = balanced_accuracy_score(cat_sub, pred_labels)
                accuracy_x = balanced_accuracy_score(cat_sub, pred_labels_x)
                accuracy_y = balanced_accuracy_score(cat_sub, pred_labels_y)
                accuracy = max(accuracy, 1 - accuracy)
                accuracy_x = max(accuracy_x, 1 - accuracy_x)
                accuracy_y = max(accuracy_y, 1 - accuracy_y)
            del X_sample, Y_sample, cat_sample
            del z_x, z_y, z_joint
            with torch.no_grad():
                z_x_test, z_y_test, z_joint_test = ModelEval(model_x, model_y, X_test, Y_test)
                mask_test = np.isin(cat_test, ['nucleus', 'far'])
                cat_sub_test = np.array(cat_test)[mask_test]
                pred_labels_test, _ = predict_labels(np.array(z_joint_test)[mask_test, :], cat_sub_test)
                pred_labels_test_x, _ = predict_labels(np.array(z_x_test)[mask_test, :], cat_sub_test)
                pred_labels_test_y, _ = predict_labels(np.array(z_y_test)[mask_test, :], cat_sub_test)
                accuracy_test = accuracy_test_x = accuracy_test_y = 0.5
                if len(np.unique(cat_sub_test)) > 1:
                    accuracy_test = balanced_accuracy_score(cat_sub_test, pred_labels_test)
                    accuracy_test_x = balanced_accuracy_score(cat_sub_test, pred_labels_test_x)
                    accuracy_test_y = balanced_accuracy_score(cat_sub_test, pred_labels_test_y)
                    accuracy_test = max(accuracy_test, 1 - accuracy_test)
                    accuracy_test_x = max(accuracy_test_x, 1 - accuracy_test_x)
                    accuracy_test_y = max(accuracy_test_y, 1 - accuracy_test_y)
                del z_x_test, z_y_test, z_joint_test
                del pred_labels_test, pred_labels_test_x, pred_labels_test_y
                if Y_new is not None and X_new is not None:
                    z_x_test, z_y_test, z_joint_test = ModelEval(model_x, model_y, X_new, Y_new)
                    mask_test = np.isin(cat_new, ['nucleus', 'far'])
                    cat_sub_test = np.array(cat_new)[mask_test]
                    pred_labels_test, _ = predict_labels(np.array(z_joint_test)[mask_test, :], cat_sub_test)
                    pred_labels_test_x, _ = predict_labels(np.array(z_x_test)[mask_test, :], cat_sub_test)
                    pred_labels_test_y, _ = predict_labels(np.array(z_y_test)[mask_test, :], cat_sub_test)
                    accuracy_new = accuracy_new_x = accuracy_new_y = 0.5
                    if len(np.unique(cat_sub_test)) > 1:
                        accuracy_new = balanced_accuracy_score(cat_sub_test, pred_labels_test)
                        accuracy_new_x = balanced_accuracy_score(cat_sub_test, pred_labels_test_x)
                        accuracy_new_y = balanced_accuracy_score(cat_sub_test, pred_labels_test_y)
                        accuracy_new = max(accuracy_new, 1 - accuracy_new)
                        accuracy_new_x = max(accuracy_new_x, 1 - accuracy_new_x)
                        accuracy_new_y = max(accuracy_new_y, 1 - accuracy_new_y)
                    del z_x_test, z_y_test, z_joint_test
                    del pred_labels_test, pred_labels_test_x, pred_labels_test_y
            _log_this_epoch = args.log_every > 0 and epoch % args.log_every == 0
            if _log_this_epoch and Y_new is not None and X_new is not None:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}, Recon1: {total_loss_recon1:.4f}, Recon2: {total_loss_recon2:.4f}, Cluster: {total_loss_cluster:.4f}, acc(train): {accuracy:.3f}, acc(val): {accuracy_test:.3f}, acc_x(train): {accuracy_x:.3f}, acc_x(val): {accuracy_test_x:.3f}, acc_y(train): {accuracy_y:.3f}, acc_y(val): {accuracy_test_y:.3f}, acc_new: {accuracy_new:.3f}, acc_new_x: {accuracy_new_x:.3f}, acc_new_y: {accuracy_new_y:.3f}")
            elif _log_this_epoch:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}, Recon1: {total_loss_recon1:.4f}, Recon2: {total_loss_recon2:.4f}, Cluster: {total_loss_cluster:.4f}, acc(train): {accuracy:.3f}, acc(val): {accuracy_test:.3f}, acc_x(train): {accuracy_x:.3f}, acc_x(val): {accuracy_test_x:.3f}, acc_y(train): {accuracy_y:.3f}, acc_y(val): {accuracy_test_y:.3f}")
            if accuracy_test < lastacc + 0.001:
                flag += 1
                if (flag >= 5 and epoch >= 10) or (accuracy_test > 0.98):
                    print(f"Stopping at epoch {epoch} with Accuracy(val): {lastacc:.3f}")
                    break
            else:
                flag = 0
                best_model_x = copy.deepcopy(model_x.state_dict())
                best_model_y = copy.deepcopy(model_y.state_dict())
                lastacc = accuracy_test
                if lastacc > 0.98:
                    print(f"Stopping at epoch {epoch} with Accuracy(val): {lastacc:.3f}")
                    break
    else:
        print(f"Reached the maximum of {epochs} epochs; best Accuracy(val): {lastacc:.3f}")
    model_x.load_state_dict(best_model_x)
    model_y.load_state_dict(best_model_y)
    return model_x, model_y


def ModelEval(model_x, model_y, X, Y):
    model_x.eval()
    model_y.eval()
    if not torch.is_tensor(X):
        X = torch.tensor(X, dtype=torch.float32)
    if not torch.is_tensor(Y):
        Y = torch.tensor(Y, dtype=torch.float32)
    z_x_list, z_y_list = [], []
    with torch.no_grad():
        batch_size = 128
        dataset_x = TensorDataset(X)
        dataset_y = TensorDataset(Y)
        loader_x = DataLoader(dataset_x, batch_size=batch_size)
        loader_y = DataLoader(dataset_y, batch_size=batch_size)
        for (batch_X,) in loader_x:
            batch_X = batch_X.to(device)
            _, z_x = model_x(batch_X)
            z_x_list.append(z_x.cpu())
            del batch_X, z_x
        for (batch_Y,) in loader_y:
            batch_Y = batch_Y.to(device)
            _, z_y = model_y(batch_Y)
            z_y_list.append(z_y.cpu())
            del batch_Y, z_y
        z_x = torch.cat(z_x_list, dim=0)
        z_y = torch.cat(z_y_list, dim=0)
        z_x = z_x / torch.std(z_x, dim=0).mean()
        z_y = z_y / torch.std(z_y, dim=0).mean()
        z_joint = torch.cat([z_x, z_y], dim=1)
        return z_x.numpy(), z_y.numpy(), z_joint.numpy()
    


def get_nucleus_info(group_col='id'):
    mask = adata.obs[group_col].notna() & (adata.obs[group_col].astype(str) != 'None')
    ids = adata.obs[group_col][mask].astype(str).values
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    n_groups = len(unique_ids)
    agg = csr_matrix(
        (np.ones(len(ids), dtype=np.float32), (inverse, np.arange(len(ids)))),
        shape=(n_groups, len(ids))
    )
    nucleus_expr_mat = agg.dot(adata.X[mask.to_numpy()])
    nucleus_expr = pd.DataFrame.sparse.from_spmatrix(
        nucleus_expr_mat,
        index=unique_ids,
        columns=adata.var_names
    )
    # Do not group directly on a categorical column: after an H5AD cache reload,
    # its category order can differ from np.unique(ids).  Matching assumes that
    # expression row i, coordinate row i and output ID i describe the same
    # nucleus, so build the coordinate table from the same string IDs and
    # explicitly reindex it to nucleus_expr.
    nucleus_coord = align_group_coordinates(
        adata.obs.loc[mask, ['array_row', 'array_col']],
        ids,
        unique_ids,
    )
    nucleus_coord.index.name = group_col
    if nucleus_coord.isna().any().any():
        bad = nucleus_coord.index[nucleus_coord.isna().any(axis=1)].astype(str).tolist()[:5]
        raise ValueError(f"get_nucleus_info({group_col}): missing coordinates after ID alignment: {bad}")
    if not nucleus_coord.index.equals(nucleus_expr.index):
        raise RuntimeError(f"get_nucleus_info({group_col}): expression/coordinate ID order mismatch")
    return nucleus_expr, nucleus_coord


def match_nucleus_to_barcode(
        target_unknown_barcode,
        target_nucleus_expr,
        target_nucleus_coord,
        chunk_size=2000,
        max_dist=4,
        seed_group_col=None,
        k_nearest=128,
        min_cosine=0.01,
        allow_zero_expression=False):
    """Match candidate bins to nearby nuclei while preserving ID alignment.

    Spatial candidates are selected from actual nucleus/seed bins when
    ``seed_group_col`` is provided.  This measures distance to the nucleus
    boundary rather than to its centroid and therefore uses the full requested
    Chebyshev ``max_dist`` used by Step2 even for large nuclei. Expression similarity is an explicit
    gate; the spatial decay ranks candidates but no longer silently shrinks the
    hard radius. For bins already classified as in-cell, if sparse raw UMI
    expression leaves no nearby nucleus above the cosine gate, matching falls
    back to the nearest spatial seed.
    """
    from scipy.sparse import issparse
    if max_dist <= 0:
        raise ValueError("max_dist must be positive")
    if k_nearest <= 0:
        raise ValueError("k_nearest must be positive")

    target_unknown_barcode = pd.Index(target_unknown_barcode)
    unknown_pos = adata.obs_names.get_indexer(target_unknown_barcode)
    if (unknown_pos < 0).any():
        missing = target_unknown_barcode[unknown_pos < 0].astype(str).tolist()[:5]
        raise KeyError(f"Unknown barcodes are absent from adata: {missing}")
    unk_expr = adata.X[unknown_pos]
    unk_coord = adata.obs.iloc[unknown_pos][['array_row', 'array_col']].to_numpy(dtype=float)
    if not np.isfinite(unk_coord).all():
        raise ValueError("match_nucleus_to_barcode: candidate coordinates contain NaN/inf")

    nuc_index = target_nucleus_expr.index.to_numpy().astype(str)
    n = unk_expr.shape[0]
    matched = np.full(n, 'None', dtype=object)
    if n == 0 or nuc_index.size == 0:
        return matched

    # Second defensive alignment at the consumer boundary.
    target_nucleus_coord = target_nucleus_coord.reindex(nuc_index)
    if target_nucleus_coord.isna().any().any():
        bad = target_nucleus_coord.index[target_nucleus_coord.isna().any(axis=1)].astype(str).tolist()[:5]
        raise ValueError(f"match_nucleus_to_barcode: missing aligned nucleus coordinates: {bad}")
    if not np.array_equal(target_nucleus_coord.index.astype(str).to_numpy(), nuc_index):
        raise RuntimeError("match_nucleus_to_barcode: nucleus expression/coordinate IDs are not aligned")

    # 核表达 L2 归一化 (保持稀疏; 原实现 .values 会把 核数×基因数 整体稠密化, 可达数十 GB)
    try:
        nuc_csr = target_nucleus_expr.sparse.to_coo().tocsr().astype(np.float32)
    except Exception:
        nuc_csr = csr_matrix(np.asarray(target_nucleus_expr.values, dtype=np.float32))
    nuc_norm = np.sqrt(np.asarray(nuc_csr.multiply(nuc_csr).sum(axis=1)).ravel()).astype(np.float32)
    nuc_norm[nuc_norm == 0] = 1.0
    _inv = csr_matrix((1.0 / nuc_norm, (np.arange(nuc_norm.size), np.arange(nuc_norm.size))))
    nuc_unit = _inv @ nuc_csr          # 行 L2 归一化后的核表达, 仍为稀疏 CSR

    # bin 表达 L2 归一化 (保持稀疏)
    if issparse(unk_expr):
        unk_expr = unk_expr.tocsr().astype(np.float32)
        bin_norm = np.sqrt(unk_expr.multiply(unk_expr).sum(axis=1)).A.ravel()
    else:
        unk_expr = np.asarray(unk_expr, dtype=np.float32)
        bin_norm = np.linalg.norm(unk_expr, axis=1)
    bin_zero = bin_norm == 0
    bin_norm_safe = bin_norm.copy()
    bin_norm_safe[bin_zero] = 1.0

    # Candidate geometry: actual nucleus bins (preferred), otherwise aligned
    # centroids for backward-compatible callers.
    if seed_group_col is not None:
        if seed_group_col not in adata.obs.columns:
            raise KeyError(f"seed_group_col is absent from adata.obs: {seed_group_col}")
        seed_ids_all = adata.obs[seed_group_col].astype(str)
        seed_mask = seed_ids_all.isin(nuc_index).to_numpy()
        seed_coords = adata.obs.loc[seed_mask, ['array_row', 'array_col']].to_numpy(dtype=float)
        seed_ids = seed_ids_all.to_numpy()[seed_mask]
        id_to_expr_row = pd.Series(np.arange(nuc_index.size, dtype=np.int64), index=nuc_index)
        seed_expr_rows = id_to_expr_row.reindex(seed_ids).to_numpy(dtype=np.int64)
    else:
        seed_coords = target_nucleus_coord.to_numpy(dtype=float)
        seed_expr_rows = np.arange(nuc_index.size, dtype=np.int64)

    if seed_coords.shape[0] == 0:
        return matched
    if not np.isfinite(seed_coords).all():
        raise ValueError("match_nucleus_to_barcode: seed coordinates contain NaN/inf")

    tree = cKDTree(seed_coords)
    # The enclosing Euclidean query disk contains at most about 2*pi*r^2
    # integer grid positions. Query enough neighbors that the subsequent
    # Chebyshev filter cannot lose a valid corner candidate.
    lattice_bound = int(np.ceil(2.0 * np.pi * float(max_dist) ** 2)) + 16
    k_query = min(max(int(k_nearest), lattice_bound), seed_coords.shape[0])
    sigma = max(float(max_dist) / 2.0, 1.0)
    # Keep the cKDTree result arrays bounded when callers request a large
    # radius: query() allocates roughly two 8-byte arrays per bin×neighbor.
    max_query_pairs = 2_000_000
    query_chunk_size = min(chunk_size, max(1, max_query_pairs // k_query))

    n_chunks = (n + query_chunk_size - 1) // query_chunk_size
    for start in tqdm(
            range(0, n, query_chunk_size),
            desc="Matching barcodes to nucleus",
            total=n_chunks):
        end = min(start + query_chunk_size, n)
        query_radius = float(max_dist) * np.sqrt(2.0)
        distances, seed_neighbors = tree.query(
            unk_coord[start:end],
            k=k_query,
            # Query the enclosing Euclidean disk, then apply the exact
            # Chebyshev square below. cKDTree's upper bound is strict.
            distance_upper_bound=np.nextafter(query_radius, np.inf),
            workers=-1,
        )
        if k_query == 1:
            distances = distances[:, None]
            seed_neighbors = seed_neighbors[:, None]
        valid_pair = np.isfinite(distances) & (seed_neighbors < seed_coords.shape[0])
        if not valid_pair.any():
            continue
        rows_local, neighbor_slot = np.nonzero(valid_pair)
        seed_rows = seed_neighbors[rows_local, neighbor_slot]
        pair_delta = np.abs(
            unk_coord[start:end][rows_local] - seed_coords[seed_rows]
        )
        within_hard_radius = pair_delta.max(axis=1) <= float(max_dist)
        rows_local = rows_local[within_hard_radius]
        neighbor_slot = neighbor_slot[within_hard_radius]
        seed_rows = seed_rows[within_hard_radius]
        if rows_local.size == 0:
            continue
        cols_nuc = seed_expr_rows[seed_rows]
        d2 = distances[rows_local, neighbor_slot] ** 2

        # Many nearby seed bins belong to the same nucleus. Keep only that
        # nucleus's nearest seed for each candidate bin before expression work.
        pair_key = rows_local.astype(np.int64) * nuc_index.size + cols_nuc
        pair_order = np.lexsort((d2, pair_key))
        ordered_key = pair_key[pair_order]
        first_for_pair = np.empty(pair_order.size, dtype=bool)
        first_for_pair[0] = True
        first_for_pair[1:] = ordered_key[1:] != ordered_key[:-1]
        keep_pair = pair_order[first_for_pair]
        rows_local = rows_local[keep_pair]
        cols_nuc = cols_nuc[keep_pair]
        d2 = d2[keep_pair]

        chunk_expr = unk_expr[start:end]
        cb_norm = bin_norm_safe[start:end]
        if issparse(chunk_expr):
            chunk_unit = chunk_expr.multiply((1.0 / cb_norm)[:, None]).tocsr()
            cos = np.asarray(
                chunk_unit[rows_local].multiply(nuc_unit[cols_nuc]).sum(axis=1)
            ).ravel()
        else:
            bin_vecs = np.asarray(chunk_expr)[rows_local] / cb_norm[rows_local, None]
            nuc_vecs = nuc_unit[cols_nuc].toarray()
            cos = np.einsum('ij,ij->i', bin_vecs, nuc_vecs)

        eligible = cos >= float(min_cosine)
        score_similarity = np.maximum(cos, 0.0)
        if allow_zero_expression:
            # Raw 2-µm UMI vectors are extremely sparse: even a real adjacent
            # nucleus/cytoplasm pair can have disjoint nonzero gene support
            # (cosine=0). If *none* of a bin's nearby nuclei passes the cosine
            # gate, fall back to nearest-seed spatial ranking. Production calls
            # enable this only for bins Step5 already classified as in-cell.
            has_expression_match = grouped_any(rows_local, eligible, end - start)
            spatial_fallback_pair = ~has_expression_match[rows_local]
            eligible |= spatial_fallback_pair
            score_similarity[spatial_fallback_pair] = 1.0
        score = np.where(
            eligible,
            score_similarity * np.exp(-d2 / (2.0 * sigma * sigma)),
            0.0,
        )

        # 每个 bin 取最高分的核。显式 tie-break：score 降序、距离升序、
        # nucleus expression-row（即字典序 ID）升序；不能依赖 quicksort
        # 的非稳定等分顺序，否则 chunk_size 会改变对称边界上的归属。
        m = end - start
        best_score = np.zeros(m, dtype=np.float32)
        best_nuc = np.full(m, -1, dtype=np.int64)
        order = np.lexsort((cols_nuc, d2, -score, rows_local))
        ordered_rows = rows_local[order]
        first_for_bin = np.empty(order.size, dtype=bool)
        first_for_bin[0] = True
        first_for_bin[1:] = ordered_rows[1:] != ordered_rows[:-1]
        chosen = order[first_for_bin]
        best_score[rows_local[chosen]] = score[chosen]
        best_nuc[rows_local[chosen]] = cols_nuc[chosen]
        res = np.full(m, 'None', dtype=object)
        valid = (best_score > 0) & (best_nuc >= 0)
        res[valid] = nuc_index[best_nuc[valid]]
        matched[start:end] = res
    return matched


def detect_cell_region_no_nucleus():
    def disk(radius):                       # 圆盘核,去掉中心,等价于 get_offsets(radius)
        yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
        k = ((xx*xx + yy*yy) <= radius*radius).astype(np.float32)
        k[radius, radius] = 0.0
        return k
    
    r_small, r_large = 1, 4
    rows, cols = safe_int_coords(adata.obs, "Step7 detect")
    N = len(rows)
    # 判据量: 平滑后表达总和(即 smooth 层的 rowsum),与模拟一致。
    # 2μm 单 bin 原始 count 太稀疏,Δ 无判别力;平滑层聚合周围 shell,判别力更好。
    # 内存优化: Step3 起不再保留整份全基因组 smooth 矩阵,只在 obs['total_counts_smooth']
    #   里存每个 bin 的行和(这里唯一用到的量)。兼容旧 checkpoint(仍带 smooth 层)。
    if 'total_counts_smooth' in adata.obs:
        X_rowsum = adata.obs['total_counts_smooth'].to_numpy().astype(np.float32)
    elif 'smooth' in adata.layers:
        X_rowsum = np.asarray(adata.layers['smooth'].sum(axis=1)).ravel().astype(np.float32)
    else:
        print("[warning] Step7: neither obs['total_counts_smooth'] nor a 'smooth' layer was found; "
              "falling back to raw counts in adata.X, which separates cells from background less well.")
        X_rowsum = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.float32)
    r0, c0 = int(rows.min()), int(cols.min())
    H = int(rows.max()) - r0 + 1
    W = int(cols.max()) - c0 + 1
    gr, gc = rows - r0, cols - c0
    val_grid = np.zeros((H, W), np.float32); val_grid[gr, gc] = X_rowsum
    msk_grid = np.zeros((H, W), np.float32); msk_grid[gr, gc] = 1.0
    ks, kl = disk(r_small), disk(r_large)
    # 小邻域(半径1)均值
    s_sum = ndimage.convolve(val_grid, ks, mode='constant', cval=0.0)
    s_cnt = ndimage.convolve(msk_grid, ks, mode='constant', cval=0.0)
    small_mean = np.divide(s_sum, s_cnt, out=np.zeros_like(s_sum), where=s_cnt > 0)
    del s_sum
    # 背景: 局部大环(半径1~4) = 大盘 - 小盘, 但只统计"非细胞(outcell)" bin,
    #   避免背景被邻近高表达细胞 bin 抬高(与模拟一致)。非细胞 = pred_labels != 'incell'。
    noncell = (adata.obs['pred_labels'].astype(str).values != 'incell').astype(np.float32)
    nc_grid = np.zeros((H, W), np.float32); nc_grid[gr, gc] = noncell
    ncval_grid = val_grid * nc_grid                   # 非细胞 bin 的表达,细胞 bin 置 0
    l_ncsum = ndimage.convolve(ncval_grid, kl, mode='constant', cval=0.0)
    l_nccnt = ndimage.convolve(nc_grid,    kl, mode='constant', cval=0.0)
    s_ncsum = ndimage.convolve(ncval_grid, ks, mode='constant', cval=0.0)
    s_nccnt = ndimage.convolve(nc_grid,    ks, mode='constant', cval=0.0)
    bg_sum = l_ncsum - s_ncsum                        # 环内非细胞表达和
    bg_cnt = l_nccnt - s_nccnt                        # 环内非细胞 bin 数
    del l_ncsum, l_nccnt, s_ncsum, s_nccnt, ncval_grid, nc_grid
    bg_mean = np.divide(bg_sum, bg_cnt, out=np.zeros_like(bg_sum), where=bg_cnt > 0)
    del bg_sum
    delta = small_mean - bg_mean
    delta[(s_cnt == 0) | (bg_cnt == 0)] = 0.0         # 小邻域空 或 环内无非细胞 bin → Δ=0
    X_relative_rowsum = delta[gr, gc].astype(np.float32, copy=True)
    del delta, small_mean, bg_mean, s_cnt, bg_cnt
    del val_grid, msk_grid, ks, kl
    nucleus_id = np.where(adata.obs['pred_labels'] == 'incell')[0]
    nucleus_mask = np.isin(np.arange(len(X_relative_rowsum)), nucleus_id)
    X_relative_rowsum_nucleus = X_relative_rowsum[nucleus_mask]
    X_relative_rowsum_other = X_relative_rowsum[~nucleus_mask]
    X_relative_rowsum_nucleus = X_relative_rowsum_nucleus[X_relative_rowsum_nucleus != 0]
    X_relative_rowsum_other = X_relative_rowsum_other[X_relative_rowsum_other != 0]
    # Keep the threshold non-negative.  The previous min(max(parts), 0)
    # accidentally capped every positive data-derived cutoff at zero and made
    # background components far too easy to call as nucleus-invisible cells.
    cutoff_parts = [0.0]
    if X_relative_rowsum_nucleus.size:
        cutoff_parts.append(float(
            X_relative_rowsum_nucleus.mean() - 2 * X_relative_rowsum_nucleus.std()
        ))
    if X_relative_rowsum_other.size:
        cutoff_parts.extend([
            float(np.percentile(X_relative_rowsum_other, 90)),
            float(X_relative_rowsum_other.mean() + X_relative_rowsum_other.std()),
        ])
    cutoff = max(x for x in cutoff_parts if np.isfinite(x))
    # 判据: 表达latent判incell 且 Δ>cutoff
    #  - pred_labels_x(表达通道)提供判别力(对真细胞判别强);
    #  - 全图无区域限定,背景参与,故保留较严的 Δ>cutoff 来切断背景空间连通,
    #    避免背景 bin 连成巨型连通域 (模拟里因已限定细胞区域才用 Δ>0,此处不同)。
    if 'pred_labels_x' in adata.obs:
        expr_incell = (adata.obs['pred_labels_x'].astype(str).values == 'incell')
    else:
        expr_incell = np.ones(adata.n_obs, dtype=bool)   # 无该列时退化为纯 Δ 判据
    potential_nucleus = (adata.obs['cell_id'] == 'None') & \
        pd.Series(expr_incell, index=adata.obs.index) & \
        (X_relative_rowsum > cutoff) & (X_relative_rowsum != 0)
    #### 形状补全 (向量化: 四邻居中 potential 数 >=4 即四邻居全 potential 则补上) ####
    # 原 Python 逐 bin 循环 + pandas .iloc 索引,在 N 上百万时极慢;改为网格四邻居卷积,数学等价。
    pot_vec = potential_nucleus.values.astype(np.float32)
    pot_grid = np.zeros((H, W), np.float32)
    pot_grid[gr, gc] = pot_vec
    k4 = np.array([[0, 1, 0],
                   [1, 0, 1],
                   [0, 1, 0]], dtype=np.float32)        # 四邻居(不含中心)
    neigh_pot = ndimage.convolve(pot_grid, k4, mode='constant', cval=0.0)
    add_grid = neigh_pot >= 4                            # 四邻居全是 potential
    add_vec = add_grid[gr, gc]
    del pot_grid, neigh_pot, add_grid
    new_potential_vec = potential_nucleus.values | add_vec
    potential_nucleus = pd.Series(new_potential_vec, index=adata.obs.index)
    potential_nucleus = (adata.obs['cell_id'] == 'None') & potential_nucleus
    adata.obs['possible_nucleus'] = potential_nucleus
    #### 根据连通区域定出cell id ####
    useindex = np.where((adata.obs['possible_nucleus'].values) & (adata.obs['cell_id'].values == 'None'))[0]
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    mask_vec = np.zeros(rows.size, dtype=bool)
    mask_vec[useindex] = True
    r0, c0 = int(rows.min()), int(cols.min())
    H = int(rows.max()) - r0 + 1
    W = int(cols.max()) - c0 + 1
    grid = np.zeros((H, W), dtype=bool)
    grid[rows[mask_vec] - r0, cols[mask_vec] - c0] = True
    idx_grid = np.full((H, W), -1, dtype=np.int64)
    idx_grid[rows - r0, cols - c0] = np.arange(rows.size)
    structure = ndimage.generate_binary_structure(2, 1)
    labels, n_labels = ndimage.label(grid, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=n_labels + 1)
    valid_label = (sizes >= 4) & (sizes <= 30)
    valid_label[0] = False
    new_id_of_label = np.full(n_labels + 1, -1, dtype=np.int64)
    valid_labels = np.nonzero(valid_label)[0]
    new_id_of_label[valid_labels] = np.arange(valid_labels.size)
    lab_flat = labels.ravel()
    idx_flat = idx_grid.ravel()
    keep = valid_label[lab_flat] & (idx_flat >= 0)
    member_bin_idx = idx_flat[keep]
    member_new_id  = new_id_of_label[lab_flat[keep]]
    barcodes = adata.obs.index.to_numpy()[member_bin_idx]
    adata.obs.loc[barcodes, 'cell_id'] = np.char.add('ID_new_', member_new_id.astype(str))
    #### 再次执行match nucleus to barcode
    possible_nucleus_expr, possible_nucleus_coord = get_nucleus_info(group_col='cell_id')
    possible_nucleus_expr = possible_nucleus_expr[possible_nucleus_expr.index.str.startswith("ID_new_")]
    possible_nucleus_coord = possible_nucleus_coord[possible_nucleus_coord.index.str.startswith("ID_new_")]
    # Only extend newly detected cells into bins that the expression channel
    # already considers in-cell.  This prevents zero-count background around a
    # new component from being absorbed by the spatial fallback.
    if 'pred_labels_x' in adata.obs:
        remaining_is_cell = adata.obs['pred_labels_x'].astype(str).values == 'incell'
    else:
        remaining_is_cell = adata.obs['pred_labels'].astype(str).values == 'incell'
    remaining_barcode = adata.obs_names[
        (adata.obs['cell_id'].astype(str).values == 'None') & remaining_is_cell
    ]
    matched_ids = match_nucleus_to_barcode(
        remaining_barcode,
        possible_nucleus_expr,
        possible_nucleus_coord,
        max_dist=args.max_radius,
        seed_group_col='cell_id',
        allow_zero_expression=True,
    )
    adata.obs['cell_id_added'] = 'None'
    adata.obs.loc[remaining_barcode, 'cell_id_added'] = matched_ids
    adata.obs.loc[adata.obs['cell_id'] == 'None', 'cell_id'] = adata.obs.loc[adata.obs['cell_id'] == 'None', 'cell_id_added']


def get_inferred_cell_info():
    cell_ids = adata.obs['cell_id'].values
    unique_cells, inverse = np.unique(cell_ids, return_inverse=True)
    n_groups = len(unique_cells)
    agg = csr_matrix(
        (np.ones(len(cell_ids), dtype=np.float32), (inverse, np.arange(len(cell_ids)))),
        shape=(n_groups, len(cell_ids))
    )
    X_agg = agg.dot(adata.X)    
    keep_mask = unique_cells != 'None'
    X_agg = X_agg[keep_mask]
    kept_cells = unique_cells[keep_mask]
    cell_adata = ad.AnnData(X=csr_matrix(X_agg))
    cell_adata.obs_names = kept_cells
    cell_adata.var_names = adata.var_names
    cell_adata.obs['cell_id'] = kept_cells
    nucleus_coord = adata.obs.groupby('cell_id', observed=False)[['array_row', 'array_col']].mean()
    filtered_coord = nucleus_coord.loc[kept_cells]
    cell_adata.obs['array_row'] = filtered_coord['array_row'].values
    cell_adata.obs['array_col'] = filtered_coord['array_col'].values
    return cell_adata


def fill_cell():
    rows, cols = safe_int_coords(adata.obs, "Step7 fill_cell")
    cell_ids = adata.obs['cell_id'].to_numpy().astype(object)
    N = len(rows)

    if 'barcode_category' in adata.obs.columns:
        nucleus_mask = (adata.obs['barcode_category'].values == 'nucleus')
    else:
        nucleus_mask = np.zeros(N, dtype=bool)

    r0, c0 = int(rows.min()), int(cols.min())
    H = int(rows.max()) - r0 + 1
    W = int(cols.max()) - c0 + 1
    gr, gc = rows - r0, cols - c0

    # ====== Part 1: 每个细胞保留一个 4-连通域 ======
    is_none = (cell_ids == 'None')
    uniq_cells, inv = np.unique(cell_ids[~is_none], return_inverse=True)
    code = np.zeros(N, dtype=np.int32)
    code[~is_none] = inv + 1                       # 0 = None/背景

    code_grid = np.zeros((H, W), dtype=np.int32);  code_grid[gr, gc] = code
    idx_grid  = np.full((H, W), -1, dtype=np.int64); idx_grid[gr, gc] = np.arange(N)

    def same_cell_edges(ai, bi, ac, bc):           # 相邻且同细胞码(非None)才连边
        m = (ai >= 0) & (bi >= 0) & (ac == bc) & (ac > 0)
        return ai[m], bi[m]
    er = same_cell_edges(idx_grid[:, :-1], idx_grid[:, 1:], code_grid[:, :-1], code_grid[:, 1:])
    ed = same_cell_edges(idx_grid[:-1, :], idx_grid[1:, :], code_grid[:-1, :], code_grid[1:, :])
    src = np.concatenate([er[0], ed[0]]); dst = np.concatenate([er[1], ed[1]])
    g = coo_matrix((np.ones(src.size, np.uint8), (src, dst)), shape=(N, N))
    n_comp, comp = connected_components(g, directed=False)   # 4 邻接,每个 bin 的连通域标签
    del g, src, dst, er, ed, code_grid

    comp_cell = np.zeros(n_comp, np.int32);  comp_cell[comp] = code
    comp_size = np.bincount(comp, minlength=n_comp)
    comp_seed = np.bincount(comp, weights=nucleus_mask.astype(np.float64), minlength=n_comp) > 0
    comp_root = np.full(n_comp, N, np.int64); np.minimum.at(comp_root, comp, np.arange(N))  # 每个域最小bin下标

    # comp_cell contains repeated cell codes.  Fancy-index ``|=`` does not
    # reduce repeated indices; grouped_any performs the required OR reduction.
    cell_has_seed = grouped_any(comp_cell, comp_seed, uniq_cells.size + 1)
    cell_has_seed[0] = False
    seed_branch = cell_has_seed[comp_cell]
    BIG = N + 1
    priority = np.empty(n_comp, np.int64)
    # 有 seed 的细胞:只在含 seed 的域里选,root 越小越优先(= 原代码"第一个含seed的域")
    priority[seed_branch]  = np.where(comp_seed[seed_branch], BIG - comp_root[seed_branch], -1)
    # 无 seed 的细胞:取最大域,size 相同时 root 越小越优先(= 原代码 max(...,key=len))
    priority[~seed_branch] = comp_size[~seed_branch] * BIG - comp_root[~seed_branch]

    order = np.lexsort((priority, comp_cell))      # 每个细胞内取 priority 最大的域
    sc = comp_cell[order]
    is_best = np.empty(order.size, bool); is_best[-1] = True
    is_best[:-1] = sc[1:] != sc[:-1]
    keep_comp = np.zeros(n_comp, bool); keep_comp[order[is_best]] = True
    # A rasterized nucleus can occasionally occupy more than one 4-connected
    # component. Nucleus evidence is immutable, so retain every seed component
    # even when the cell has more than one.
    keep_comp |= comp_seed

    new_cell_ids = cell_ids.copy()
    new_cell_ids[(~is_none) & (~keep_comp[comp])] = 'None'
    del comp_cell, comp_size, comp_seed, comp_root
    del cell_has_seed, seed_branch, priority, order, sc, is_best, keep_comp, comp, code

    # ====== Part 2: majority voting 填补,跑 2 轮 ======
    is_none2 = (new_cell_ids == 'None')
    uniq2, inv2 = np.unique(new_cell_ids[~is_none2], return_inverse=True)
    code_to_id = np.empty(uniq2.size + 1, dtype=object)
    code_to_id[0] = 'None'; code_to_id[1:] = uniq2
    filled = np.zeros(N, np.int32); filled[~is_none2] = inv2 + 1

    grid = np.zeros((H, W), np.int32)
    grid[gr, gc] = filled
    valid_grid = idx_grid >= 0
    del idx_grid
    # Fill holes only; never smooth across or overwrite an existing cell ID.
    grid = majority_fill_labels(grid, valid_mask=valid_grid, rounds=2)
    filled = grid[gr, gc]

    return code_to_id[filled]


def open_image_lazily(path):
    """Open a TIFF image for numpy-style slicing without loading it into memory.

    Returns (image, store). ``store`` must be closed when done (None when the
    whole image had to be loaded because zarr is unavailable).
    """
    try:
        import zarr
        store = imread(path, aszarr=True)
        image = zarr.open(store, mode='r')
        if not hasattr(image, 'shape'):  # pyramidal TIFF: level 0 is full resolution
            image = image['0']
        return image, store
    except Exception as e:
        print(f"[warning] lazy image reading is unavailable ({e}); loading the whole image into memory.")
        return imread(path), None


def image_percentiles(image, percentiles, max_chunk_elements=16 * 1024 ** 2):
    """Whole-image percentiles, equal to np.percentile(image, p, keepdims=True).

    Integer images of up to 16 bits are streamed through a histogram, so the
    image is never loaded or copied as a whole. Other types fall back to
    np.percentile on the loaded image.
    """
    dtype = np.dtype(image.dtype)
    if dtype.kind not in 'ui' or dtype.itemsize > 2:
        full = np.asarray(image[...])
        return [np.percentile(full, p, axis=None, keepdims=True) for p in percentiles]
    offset = -int(np.iinfo(dtype).min)
    n_values = 1 << (8 * dtype.itemsize)
    hist = np.zeros(n_values, dtype=np.int64)
    row_elements = max(int(np.prod(image.shape[1:])), 1)
    chunk_rows = max(1, max_chunk_elements // row_elements)
    for r0 in range(0, image.shape[0], chunk_rows):
        block = np.asarray(image[r0:r0 + chunk_rows]).ravel()
        if offset:
            block = block.astype(np.int64) + offset
        hist += np.bincount(block, minlength=n_values)
    cdf = np.cumsum(hist)
    n = int(cdf[-1])

    def order_statistic(k):
        return float(np.searchsorted(cdf, k, side='right') - offset)

    results = []
    for p in percentiles:
        # Same 'linear' interpolation as np.percentile.
        virtual = (n - 1) * np.true_divide(p, 100)
        lower = int(np.floor(virtual))
        upper = min(lower + 1, n - 1)
        gamma = virtual - lower
        a, b = order_statistic(lower), order_statistic(upper)
        diff = b - a
        value = b - diff * (1 - gamma) if gamma >= 0.5 else a + diff * gamma
        results.append(np.full((1,) * len(image.shape), value, dtype=np.float64))
    return results


REQUIRED_POSITION_COLUMNS = (
    'barcode', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres',
)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "MABLE: cell segmentation for Visium HD (2 um bins) from gene expression "
            "and the matched H&E image."
        ),
        epilog=(
            "Steps 1-6 are cached under <base_dir>/patch/step_results/ and reused when "
            "inputs and parameters are unchanged. Delete <base_dir>/patch/ to force a full rerun."
        ),
    )
    io = parser.add_argument_group("input / output (required)")
    io.add_argument("--base_dir", required=True,
                    help="Working directory. Intermediate files and checkpoints go to <base_dir>/patch/.")
    io.add_argument("--output_dir", required=True,
                    help="Directory for the final results.")
    io.add_argument("--input_h5", required=True,
                    help="Space Ranger 2 um matrix: square_002um/filtered_feature_bc_matrix.h5.")
    io.add_argument("--json_path", required=True,
                    help="Space Ranger scale factors: square_002um/spatial/scalefactors_json.json.")
    io.add_argument("--parquet_path", required=True,
                    help="Space Ranger bin positions: square_002um/spatial/tissue_positions.parquet.")
    io.add_argument("--image_path", required=True,
                    help="Full-resolution RGB H&E image (e.g. *_tissue_image.btf).")

    run = parser.add_argument_group("run options")
    run.add_argument("--n_core", type=int, default=4,
                     help="CPU workers for expression smoothing in Step 3 (default: %(default)s).")
    run.add_argument("--max_radius", type=int, default=4,
                     help="Maximum distance, in bins, from a nucleus for barcode classification "
                          "and bin-to-nucleus matching (default: %(default)s).")
    run.add_argument("--random_seed", type=int, default=0,
                     help="Seed for patch sampling and model training (default: %(default)s).")
    run.add_argument("--log_every", type=int, default=10,
                     help="Print Step 5 training metrics every N epochs; 0 prints only the "
                          "early-stopping summary (default: %(default)s).")

    sd = parser.add_argument_group("StarDist nucleus detection (Step 1)")
    sd.add_argument("--stardist_prob_thresh", type=float, default=0.01,
                    help="Probability threshold. The low default keeps faint nuclei; raise it "
                         "for more conservative detection (default: %(default)s).")
    sd.add_argument("--stardist_nms_thresh", type=float, default=0.001,
                    help="Non-maximum-suppression threshold (default: %(default)s).")

    pm = parser.add_argument_group("pretrained models (Step 5, optional)")
    pm.add_argument("--model_x_path", type=str, default="",
                    help="Pretrained expression autoencoder (model_x_*.pth). Give together with "
                         "--model_y_path to skip training. Only valid for data with the same gene "
                         "panel as the training data.")
    pm.add_argument("--model_y_path", type=str, default="",
                    help="Pretrained image autoencoder (model_y_*.pth). Give together with --model_x_path.")
    return parser


def _format_bytes(n_bytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n_bytes < 1024 or unit == "TB":
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024.0


def check_inputs(args):
    """Check every input before any long-running step starts.

    All problems are collected and reported together, so a wrong path is found
    in seconds instead of after StarDist has run for hours.
    """
    errors, notes = [], []
    info = {'n_genes': None, 'n_bins': None, 'image_shape': None, 'image_dtype': None}

    def need_file(path, flag):
        if not path:
            errors.append(f"{flag} is empty.")
            return False
        if not os.path.isfile(path):
            errors.append(f"{flag}: file not found: {path}")
            return False
        return True

    # scalefactors_json.json
    if need_file(args.json_path, "--json_path"):
        try:
            with open(args.json_path, 'r', encoding='utf-8') as f:
                scalefactors = json.load(f)
            if 'spot_diameter_fullres' not in scalefactors:
                errors.append(f"--json_path: key 'spot_diameter_fullres' is missing in {args.json_path}. "
                              "Use the scalefactors_json.json of the square_002um output.")
        except (OSError, ValueError) as e:
            errors.append(f"--json_path: cannot read JSON ({e}).")

    # tissue_positions.parquet: only the schema is read here.
    if need_file(args.parquet_path, "--parquet_path"):
        try:
            import pyarrow.parquet as pq
            columns = set(pq.read_schema(args.parquet_path).names)
            missing = [c for c in REQUIRED_POSITION_COLUMNS if c not in columns]
            if missing:
                errors.append(f"--parquet_path: missing columns {missing}. "
                              "Expected the Space Ranger tissue_positions.parquet.")
        except Exception as e:
            errors.append(f"--parquet_path: cannot read parquet file ({e}).")

    # filtered_feature_bc_matrix.h5: count gene-expression features without loading the matrix.
    if need_file(args.input_h5, "--input_h5"):
        try:
            import h5py
            with h5py.File(args.input_h5, 'r') as f:
                if 'matrix' not in f:
                    errors.append("--input_h5: not a 10x Genomics feature-barcode matrix "
                                  "(no 'matrix' group).")
                else:
                    info['n_bins'] = int(f['matrix/shape'][1])
                    features = f['matrix/features']
                    if 'feature_type' in features:
                        feature_type = features['feature_type'][:]
                        info['n_genes'] = int(np.sum(feature_type == b'Gene Expression'))
                    else:
                        info['n_genes'] = int(f['matrix/shape'][0])
        except Exception as e:
            errors.append(f"--input_h5: cannot read HDF5 file ({e}).")

    # H&E image: only the header is read here.
    if need_file(args.image_path, "--image_path"):
        try:
            import tifffile
            with tifffile.TiffFile(args.image_path) as tif:
                series = tif.series[0]
                shape, dtype = tuple(series.shape), np.dtype(series.dtype)
            if len(shape) != 3 or shape[-1] != 3:
                errors.append(f"--image_path: expected an RGB image with shape (height, width, 3), "
                              f"got {shape}.")
            elif min(shape[0], shape[1]) < 512:
                errors.append(f"--image_path: image is too small ({shape[1]} x {shape[0]} px); "
                              "StarDist tiling needs at least 512 px per side.")
            else:
                info['image_shape'], info['image_dtype'] = shape, dtype
        except Exception as e:
            errors.append(f"--image_path: cannot read TIFF header ({e}).")

    # numeric options
    if args.n_core < 1:
        errors.append("--n_core must be >= 1.")
    elif args.n_core > multiprocessing.cpu_count():
        notes.append(f"--n_core={args.n_core} is larger than the {multiprocessing.cpu_count()} "
                     "detected CPU cores.")
    if args.max_radius < 1:
        errors.append("--max_radius must be >= 1.")
    elif args.max_radius > 8:
        notes.append("--max_radius > 8 has not been tested; the default is 4.")
    if args.log_every < 0:
        errors.append("--log_every must be >= 0.")
    if not 0.0 < args.stardist_prob_thresh < 1.0:
        errors.append("--stardist_prob_thresh must be between 0 and 1.")
    if not 0.0 < args.stardist_nms_thresh < 1.0:
        errors.append("--stardist_nms_thresh must be between 0 and 1.")

    # pretrained models: both or neither, and they must fit this data.
    if bool(args.model_x_path) != bool(args.model_y_path):
        errors.append("--model_x_path and --model_y_path must be given together "
                      "(or both left out to train from scratch).")
    elif args.model_x_path:
        ok_x = need_file(args.model_x_path, "--model_x_path")
        ok_y = need_file(args.model_y_path, "--model_y_path")
        if ok_x:
            try:
                state_x = torch.load(args.model_x_path, map_location='cpu', weights_only=True)
                weight = state_x.get('encoder.0.weight') if isinstance(state_x, dict) else None
                if weight is None:
                    errors.append(f"--model_x_path: {args.model_x_path} is not a MABLE expression "
                                  "model (model_x_*.pth). Check that x and y were not swapped.")
                else:
                    n_in = int(weight.shape[1])
                    if info['n_genes'] is not None and n_in != info['n_genes']:
                        errors.append(
                            f"--model_x_path was trained on {n_in} genes, but --input_h5 has "
                            f"{info['n_genes']} genes. Pretrained weights only work with the same "
                            "gene panel; leave out --model_x_path/--model_y_path to train on this data.")
                    else:
                        Exp_Autoencoder(n_in, 128).load_state_dict(state_x)
            except Exception as e:
                errors.append(f"--model_x_path: cannot load weights ({e}).")
        if ok_y:
            try:
                state_y = torch.load(args.model_y_path, map_location='cpu', weights_only=True)
                Img_AutoEncoderModel().load_state_dict(state_y)
            except Exception as e:
                errors.append(f"--model_y_path: not a MABLE image model (model_y_*.pth) or cannot "
                              f"be loaded ({type(e).__name__}). Check that x and y were not swapped.")

    # output locations must be writable (only created once everything else is valid)
    for flag, path in (() if errors else (("--base_dir", args.base_dir), ("--output_dir", args.output_dir))):
        try:
            os.makedirs(path, exist_ok=True)
            if not os.access(path, os.W_OK):
                errors.append(f"{flag}: directory is not writable: {path}")
        except OSError as e:
            errors.append(f"{flag}: cannot create directory {path} ({e}).")

    if errors:
        print("Input check failed:", file=sys.stderr)
        for message in errors:
            print(f"  - {message}", file=sys.stderr)
        print("Run with --help for the expected inputs.", file=sys.stderr)
        sys.exit(2)
    for message in notes:
        print(f"[note] {message}")
    return info


parser = build_arg_parser()
args = parser.parse_args()
input_info = check_inputs(args)
RUN_START_TIME = time.time()
print("Input check passed.")
print(f"  expression : {input_info['n_bins']:,} bins x {input_info['n_genes']:,} genes")
_img_h, _img_w = input_info['image_shape'][:2]
_img_bytes = int(np.prod(input_info['image_shape'])) * input_info['image_dtype'].itemsize
print(f"  image      : {_img_w:,} x {_img_h:,} px, {input_info['image_dtype']} "
      f"({_format_bytes(_img_bytes)} uncompressed)")

random.seed(args.random_seed)
np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.random_seed)

# prepare variables
patch_dir = os.path.join(args.base_dir, 'patch')
step1_path = os.path.join(patch_dir, "step_results", "adata_step1.h5ad")
step1_gdf_path = os.path.join(patch_dir, "step_results", "nucleus_gdf.pkl")
step1_version_path = os.path.join(patch_dir, "step_results", "adata_step1.version.txt")
step2_path = os.path.join(patch_dir, "step_results", "adata_step2.h5ad")
step2_version_path = os.path.join(patch_dir, "step_results", "adata_step2.version.txt")
step3_path = os.path.join(patch_dir, "step_results", "adata_step3.h5ad")
step3_version_path = os.path.join(patch_dir, "step_results", "adata_step3.version.txt")
step3_manifest_path = os.path.join(patch_dir, "step_results", "adata_step3.manifest.json")
step4_marker_path = os.path.join(patch_dir, "step_results", "step4_done.txt")
step4_manifest_path = os.path.join(patch_dir, "step_results", "step4_outputs.manifest.json")
step5_path = os.path.join(patch_dir, "step_results", "adata_step5.h5ad")
step5_version_path = os.path.join(patch_dir, "step_results", "adata_step5.version.txt")
step6_path = os.path.join(patch_dir, "step_results", "adata_step6_part.h5ad")
step6_version_path = os.path.join(patch_dir, "step_results", "adata_step6_part.version.txt")


def input_file_signature(path):
    """Small cache signature without reading a potentially huge input file."""
    absolute = os.path.abspath(path)
    try:
        stat = os.stat(absolute)
        return {'path': absolute, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    except OSError:
        return {'path': absolute, 'missing': True}


STEP1_CACHE_VERSION = json.dumps({
    'algorithm': '2026-09-02-original-v1-stardist-barcode-alignment-v1',
    'model': '2D_versatile_he',
    'normalization_percentiles': [5, 95],
    'predict_instances_big': {
        'block_size': 4096,
        'min_overlap': 128,
        'context': 128,
        'n_tiles': [4, 4, 1],
    },
    'prob_thresh': args.stardist_prob_thresh,
    'nms_thresh': args.stardist_nms_thresh,
    'input_h5': input_file_signature(args.input_h5),
    'image': input_file_signature(args.image_path),
    'positions': input_file_signature(args.parquet_path),
}, sort_keys=True)
STEP2_CACHE_VERSION = json.dumps({
    'algorithm': '2026-08-28-chebyshev-neighborhood-v1',
    'max_radius': args.max_radius,
    'upstream': STEP1_CACHE_VERSION,
}, sort_keys=True)
STEP3_CACHE_VERSION = json.dumps({
    'algorithm': '2026-08-28-sparse-shell-smoothing-v1',
    'grid_size': 300,
    'buffer_radius': 8,
    'weights': [4.0, 2.0, 1.0],
    'upstream': STEP2_CACHE_VERSION,
}, sort_keys=True)
STEP4_CACHE_VERSION = json.dumps({
    'algorithm': '2026-08-28-rgb-filter-v1',
    'global_quantile': 0.85,
    'random_seed': args.random_seed,
    'scalefactors': input_file_signature(args.json_path),
    'upstream': STEP3_CACHE_VERSION,
}, sort_keys=True)
_model_x_signature = input_file_signature(args.model_x_path) if args.model_x_path else None
_model_y_signature = input_file_signature(args.model_y_path) if args.model_y_path else None
STEP5_CACHE_VERSION = json.dumps({
    'algorithm': '2026-08-28-best-checkpoint-deepcopy-v2',
    'random_seed': args.random_seed,
    'model_x': _model_x_signature,
    'model_y': _model_y_signature,
    'upstream': STEP4_CACHE_VERSION,
}, sort_keys=True)
STEP6_CACHE_VERSION = json.dumps({
    'algorithm': '2026-08-28-inline-assignment-helpers-v5',
    'max_radius': args.max_radius,
    'upstream': STEP5_CACHE_VERSION,
}, sort_keys=True)


def cache_marker_matches(marker_path, expected):
    try:
        with open(marker_path, 'r', encoding='utf-8') as f:
            return f.read().strip() == expected
    except OSError:
        return False


def write_cache_marker(marker_path, value):
    """Publish a cache marker only after all outputs for that step exist."""
    tmp_path = f"{marker_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(value + '\n')
        os.replace(tmp_path, marker_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def atomic_write_json(value, output_path):
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(value, f, sort_keys=True)
            f.write('\n')
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_json_file(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def step3_artifacts_complete():
    manifest = load_json_file(step3_manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('patch_num'), int):
        return False
    patch_count = manifest['patch_num']
    if patch_count <= 0:
        return False
    for patch_id in range(patch_count):
        expected = (
            os.path.join(patch_dir, 'patch_file', f'patch_{patch_id}.h5ad'),
            os.path.join(patch_dir, 'buffer_file', f'buffer_{patch_id}.h5ad'),
            os.path.join(patch_dir, 'smoothed_file', f'smoothed_{patch_id}.h5ad'),
        )
        if not all(os.path.exists(path) for path in expected):
            return False
    return True


def step4_artifacts_complete():
    manifest = load_json_file(step4_manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('patch_ids'), list):
        return False
    patch_ids = manifest['patch_ids']
    if not patch_ids:
        return False
    for patch_id in patch_ids:
        if not isinstance(patch_id, int):
            return False
        expected = (
            os.path.join(patch_dir, 'filtered_file', f'filtered_{patch_id}.h5ad'),
            os.path.join(patch_dir, 'filtered_file', f'{patch_id}_patches.pkl'),
        )
        if not all(os.path.exists(path) for path in expected):
            return False
    return True


def atomic_write_h5ad(target_adata, output_path):
    """Avoid publishing a partially written H5AD after an interrupted run."""
    tmp_path = f"{output_path}.tmp.{os.getpid()}.h5ad"
    try:
        target_adata.write_h5ad(tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def atomic_pickle_dump(value, output_path):
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, 'wb') as f:
            pickle.dump(value, f)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def remove_generated_files(directory, predicate):
    """Remove only this workflow's named intermediates before rebuilding."""
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if predicate(name) and os.path.isfile(path):
            os.unlink(path)


# prepare file system
os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(patch_dir, exist_ok=True)
os.makedirs(os.path.join(patch_dir, "patch_file"), exist_ok=True)
os.makedirs(os.path.join(patch_dir, "buffer_file"), exist_ok=True)
os.makedirs(os.path.join(patch_dir, "smoothed_file"), exist_ok=True)
os.makedirs(os.path.join(patch_dir, "filtered_file"), exist_ok=True)
os.makedirs(os.path.join(patch_dir, "step_results"), exist_ok=True)

# prepare environment
if torch.backends.mps.is_available():
    device = torch.device('mps')
elif torch.cuda.is_available():
    device = torch.device('cuda') 
else: 
    device = torch.device('cpu')
print(f"Compute device for model training: {device}")

detected_cores = multiprocessing.cpu_count()
print(f"Detected {detected_cores} CPU cores, using n_core={args.n_core}")

tqdm.pandas()

# Check Step
print("Checking cached data...")
step1finish = False
step2finish = False
step3finish = False
step4finish = False
step5finish = False
step6finish = False
if os.path.exists(step1_path) and os.path.exists(step1_gdf_path):
    step1finish = cache_marker_matches(step1_version_path, STEP1_CACHE_VERSION)
if os.path.exists(step1_path) and not step1finish:
    print("Step1: Found an old/incompatible cache; Step1 and all downstream steps will be recomputed.")

if step1finish and os.path.exists(step2_path):
    step2finish = cache_marker_matches(step2_version_path, STEP2_CACHE_VERSION)
if step2finish and os.path.exists(step3_path):
    step3finish = (
        cache_marker_matches(step3_version_path, STEP3_CACHE_VERSION)
        and step3_artifacts_complete()
    )
if step3finish and os.path.exists(step4_marker_path):
    step4finish = (
        cache_marker_matches(step4_marker_path, STEP4_CACHE_VERSION)
        and step4_artifacts_complete()
    )
if step4finish and os.path.exists(step5_path):
    step5finish = cache_marker_matches(step5_version_path, STEP5_CACHE_VERSION)
if step5finish and os.path.exists(step6_path):
    step6finish = cache_marker_matches(step6_version_path, STEP6_CACHE_VERSION)
if os.path.exists(step6_path) and not step6finish:
    print("Step6: Found an old/incompatible cache; it will be recomputed safely.")


# Step1
if not step1finish:
    print("Step1: Predicting cell nucleus and performing spatial join...")
    colors = ["#ada9a9", "#eaced7", "#e6b4c2", "#e39bae", 
        "#df8199", "#db6785", "#d74d70", "#d4345c", "#d01a47", "#cc0033"]
    # StarDist/TensorFlow are imported here so that --help and the input check stay fast.
    from stardist.models import StarDist2D
    from csbdeep.data import Normalizer
    from csbdeep.utils import normalize_mi_ma

    class WholeImagePercentileNormalizer(Normalizer):
        """csbdeep.utils.normalize(img, 5, 95), applied block by block.

        The percentiles come from the whole image and each block gets the same
        arithmetic as normalizing the whole image at once, so the result is
        unchanged while no float32 copy of the full image is held in memory.
        """
        def __init__(self, mi, ma):
            self.mi, self.ma = mi, ma

        def before(self, x, axes):
            return normalize_mi_ma(x, self.mi, self.ma, clip=False, eps=1e-20, dtype=np.float32)

        def after(self, mean, scale, axes):
            raise NotImplementedError

        @property
        def do_after(self):
            return False

    img, img_store = open_image_lazily(args.image_path)
    print("Step1: computing whole-image intensity percentiles (5%, 95%)...")
    img_mi, img_ma = image_percentiles(img, [5, 95])
    # StarDist needs block_size <= image side; images of at least 4096 px use 4096 as before.
    _img_min_side = int(min(img.shape[0], img.shape[1]))
    stardist_block_size = 4096 if _img_min_side >= 4096 else (_img_min_side // 16) * 16
    model = StarDist2D.from_pretrained('2D_versatile_he')
    # StarDist prints its own calibrated defaults when loading; these values override them.
    print(f"Step1: StarDist thresholds used: prob_thresh={args.stardist_prob_thresh}, "
          f"nms_thresh={args.stardist_nms_thresh}")
    _, polys = model.predict_instances_big(
        img,
        axes='YXC',
        block_size=stardist_block_size,
        prob_thresh=args.stardist_prob_thresh,
        nms_thresh=args.stardist_nms_thresh,
        min_overlap=128,
        context=128,
        normalizer=WholeImagePercentileNormalizer(img_mi, img_ma),
        n_tiles=(4, 4, 1),
        labels_out=False,  # only the polygons are used; skip the full-size label image
    )
    if img_store is not None:
        img_store.close()
    geometries = []
    for nuclei in range(len(polys['coord'])):
        coords = [(y, x) for x, y in zip(polys['coord'][nuclei][0], polys['coord'][nuclei][1])]
        geometries.append(Polygon(coords))
    gdf = gpd.GeoDataFrame(geometry=geometries)
    gdf['id'] = [f"ID_{i+1}" for i, _ in enumerate(gdf.index)]
    gdf['area'] = gdf['geometry'].area
    if 'prob' in polys:
        gdf['prob'] = np.asarray(polys['prob'], dtype=float)

    adata = sc.read_10x_h5(args.input_h5)
    df_tissue_positions = pd.read_parquet(args.parquet_path)
    adata = attach_tissue_positions(adata, df_tissue_positions)
    geometry = [Point(xy) for xy in zip(adata.obs['pxl_col_in_fullres'], adata.obs['pxl_row_in_fullres'])]
    gdf_coordinates = gpd.GeoDataFrame(adata.obs, geometry=geometry)
    result_spatial_join = gpd.sjoin(gdf_coordinates, gdf, how='left', predicate='within')
    result_spatial_join['is_within_polygon'] = ~result_spatial_join['index_right'].isna()
    result_unique = result_spatial_join.drop_duplicates(subset='index')
    result_unique = result_unique.reindex(adata.obs.index)
    adata.obs['is_within_polygon'] = result_unique['is_within_polygon']
    adata.obs['id'] = result_unique['id']
    atomic_write_h5ad(adata, step1_path)
    atomic_pickle_dump(gdf, step1_gdf_path)
    write_cache_marker(step1_version_path, STEP1_CACHE_VERSION)
    # 内存优化: 及时释放整张(float32)图、StarDist 标签图以及 geopandas 中间对象,
    # 否则它们会一路存活到 Step2/Step3/Step4,与后续大内存操作叠加。
    del img, model, polys, geometries, gdf
    del df_tissue_positions, geometry, gdf_coordinates, result_spatial_join, result_unique
    gc.collect()
else:
    adata = sc.read_h5ad(step1_path)
    print("Step1: Skipped. Loaded results from cache.")


# Step2 处理注释细胞核、细胞外的任务
if not step2finish:
    print("Step2: Classifying barcodes...")
    _step2_rows, _step2_cols = safe_int_coords(adata.obs, "Step2")
    coords = np.stack([_step2_rows, _step2_cols], axis=1).astype(np.int32)
    nucleus_mask = adata.obs['is_within_polygon'].fillna(False).to_numpy(dtype=bool)
    nucleus_coords = coords[nucleus_mask]
    if nucleus_coords.shape[0] == 0:
        raise RuntimeError(
            "Step2: StarDist produced no nucleus-overlapping bins. Check the image/coordinates "
            "and StarDist thresholds before continuing."
        )
    tree = KDTree(nucleus_coords)
    _, idx = tree.query(coords)
    nearest = nucleus_coords[idx].astype(np.int32)
    dx = np.abs(coords[:,0] - nearest[:,0])
    dy = np.abs(coords[:,1] - nearest[:,1]) 
    cheb_dist = np.maximum(dx, dy)
    categories = np.full(len(coords), 'far', dtype=object)
    categories[nucleus_mask] = 'nucleus'
    neighbor_mask = (~nucleus_mask) & (cheb_dist <= args.max_radius)
    categories[neighbor_mask] = [
        f'neighbor{int(d)}' for d in cheb_dist[neighbor_mask]
    ]
    adata.obs['barcode_category'] = categories
    adata.var_names_make_unique()
    atomic_write_h5ad(adata, step2_path)
    write_cache_marker(step2_version_path, STEP2_CACHE_VERSION)
else:
    adata = sc.read_h5ad(step2_path)
    print("Step2: Skipped. Loaded results from cache.")


# Step3 平滑表达
if not step3finish:
    print("Step3: Smoothing expression data...")
    # A changed input/radius can reduce the number of patches. Remove only
    # workflow-generated patch artifacts so surplus files from an older run
    # cannot be counted or consumed on the next cache hit.
    remove_generated_files(
        os.path.join(patch_dir, "patch_file"),
        lambda name: name.startswith("patch_") and name.endswith(".h5ad"),
    )
    remove_generated_files(
        os.path.join(patch_dir, "buffer_file"),
        lambda name: name.startswith("buffer_") and name.endswith(".h5ad"),
    )
    remove_generated_files(
        os.path.join(patch_dir, "smoothed_file"),
        lambda name: name.startswith("smoothed_") and name.endswith(".h5ad"),
    )
    adata.var_names_make_unique()
    patch_num = prepare_patch_file(adata, grid_size=300, patch_dir=patch_dir, max_radius=8)
    patch_files  = [os.path.join(patch_dir, "patch_file", f"patch_{i}.h5ad") for i in range(patch_num)]
    buffer_files = [os.path.join(patch_dir, "buffer_file",  f"buffer_{i}.h5ad") for i in range(patch_num)]
    output_files = [os.path.join(patch_dir, "smoothed_file", f"smoothed_{i}.h5ad") for i in range(patch_num)]
    Parallel(n_jobs=args.n_core, backend="loky")(
        tqdm(
            (delayed(process_patch)(pf, bf, [4.0, 2.0, 1.0], of)
             for pf, bf, of in zip(patch_files, buffer_files, output_files)),
            total=patch_num,
            desc="Processing patches"
        )
    )
    # 内存优化: 合并后的 smooth 层在后续步骤里唯一的用途是 Step7 的"每行行和"(见 detect),
    #   Step5 用的是每个 patch 自己的 smoothed/filtered 文件, 不是这个合并层。
    #   因此这里不再构造整份全基因组 smooth 矩阵(原来的 .copy()+.tolil() 是内存杀手),
    #   只累计每个 bin 的平滑行和, 存进 obs['total_counts_smooth']。
    smooth_rowsum = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.float32)  # 缺省回退: 原始行和
    for patch_id in tqdm(range(patch_num), desc="Collecting patch rowsums"):
        output_file = output_files[patch_id]
        if not os.path.exists(output_file):
            continue
        patch_adata = sc.read_h5ad(output_file)
        patch_idx = adata.obs_names.get_indexer(patch_adata.obs_names)
        valid = patch_idx >= 0
        if valid.sum() > 0:
            rs = np.asarray(patch_adata.layers["smooth"][valid].sum(axis=1)).ravel().astype(np.float32)
            smooth_rowsum[patch_idx[valid]] = rs
        del patch_adata
    adata.obs["total_counts_smooth"] = smooth_rowsum
    atomic_write_h5ad(adata, step3_path)
    atomic_write_json({'patch_num': int(patch_num)}, step3_manifest_path)
    write_cache_marker(step3_version_path, STEP3_CACHE_VERSION)
    del smooth_rowsum
    gc.collect()
else:
    patch_num = int(load_json_file(step3_manifest_path)['patch_num'])
    adata = sc.read_h5ad(step3_path)
    print("Step3: Skipped. Loaded results from cache.")


# Step4 去除空白区域
if not step4finish:
    print("Step4: Removing empty regions...")
    # Step4 can be invalidated independently (for example by a changed image
    # scale JSON). Clear only its own outputs; otherwise a patch that now has
    # zero kept bins leaves a stale filtered file for Step5 to consume.
    remove_generated_files(
        os.path.join(patch_dir, "filtered_file"),
        lambda name: (
            (name.startswith("filtered_") and name.endswith(".h5ad"))
            or name.endswith("_patches.pkl")
        ),
    )
    # 内存优化: 惰性打开整图, 只在需要时读取"窗口", 避免整张(float32)图常驻。
    # 说明: 本步只做 mean-RGB 相对阈值筛选(按 85% 分位), 而 normalize 是一个全局仿射变换,
    #   对"和"的相对排序不产生影响 → 直接用原始像素窗口, keep/remove 判定与归一化后完全一致
    #   (仅存进 obs 的 mean_R/G/B 绝对量级不同, 且这些列下游未使用)。
    try:
        import zarr
        _img_store = imread(args.image_path, aszarr=True)
        _img_z = zarr.open(_img_store, mode='r')
        img_height, img_width = _img_z.shape[:2]
        def read_window(r0, r1, c0, c1):
            return np.asarray(_img_z[r0:r1, c0:c1])
    except Exception as _e:
        print(f"[warning] Step4: lazy image reading is unavailable ({_e}); loading the whole image "
              "into memory instead (higher memory use).")
        _img_full = imread(args.image_path)
        img_height, img_width = _img_full.shape[:2]
        def read_window(r0, r1, c0, c1):
            return _img_full[r0:r1, c0:c1]
    keep_indices = []
    with open(args.json_path, 'r') as f:
        square_size = json.load(f)['spot_diameter_fullres']
    all_rgb_values = []
    input_folder = os.path.join(args.base_dir, "patch", "smoothed_file")
    _step4_rng = random.Random(args.random_seed + 4)
    for patch_id in _step4_rng.sample(
            range(patch_num),
            k=int(min(max(5, np.ceil(patch_num / 5)), patch_num))):
        input_file = os.path.join(input_folder, f"smoothed_{patch_id}.h5ad")
        thisadata = sc.read_h5ad(input_file, backed='r')
        obs_df = thisadata.obs.copy()   # 拷贝出 obs
        thisadata.file.close()
        del thisadata  # 释放 backed 模式的对象
        # 只保留坐标为"有限正数"的 bin(丢弃 NaN/inf/≤0), 否则 min/max 得到 NaN → int(NaN) 崩溃
        _finite = (np.isfinite(obs_df['pxl_row_in_fullres']) & np.isfinite(obs_df['pxl_col_in_fullres'])
                   & (obs_df['pxl_row_in_fullres'] > 0) & (obs_df['pxl_col_in_fullres'] > 0))
        obs_df = obs_df[_finite].copy()
        if obs_df.empty:            # 该采样 patch 内无有效坐标 bin, 跳过
            del obs_df
            continue
        # 图像裁剪区域
        row_min = max(0, int(obs_df['pxl_row_in_fullres'].min() - 100))
        row_max = min(img_height, int(obs_df['pxl_row_in_fullres'].max() + 100))
        col_min = max(0, int(obs_df['pxl_col_in_fullres'].min() - 100))
        col_max = min(img_width, int(obs_df['pxl_col_in_fullres'].max() + 100))
        cropped_img = read_window(row_min, row_max, col_min, col_max)
        # 修正坐标
        obs_df['pxl_row_in_fullres_adj'] = obs_df['pxl_row_in_fullres'] - row_min
        obs_df['pxl_col_in_fullres_adj'] = obs_df['pxl_col_in_fullres'] - col_min
        obs_df['pxl_row'] = np.floor(obs_df['pxl_row_in_fullres_adj']) + 0.5
        obs_df['pxl_col'] = np.floor(obs_df['pxl_col_in_fullres_adj']) + 0.5
        obs_df['row_start'] = (obs_df['pxl_row'] - square_size / 2).astype(int)
        obs_df['row_end'] = (obs_df['pxl_row'] + square_size / 2).astype(int)
        obs_df['col_start'] = (obs_df['pxl_col'] - square_size / 2).astype(int)
        obs_df['col_end'] = (obs_df['pxl_col'] + square_size / 2).astype(int)

        for idx, (row_start, row_end, col_start, col_end) in enumerate(zip(
            obs_df['row_start'], obs_df['row_end'], obs_df['col_start'], obs_df['col_end'])):
            if (row_start < 0 or row_end > cropped_img.shape[0] or col_start < 0 or col_end > cropped_img.shape[1]):
                continue
            patch = cropped_img[row_start:row_end, col_start:col_end]
            mean_rgb = np.mean(patch, axis=(0, 1)).sum()
            all_rgb_values.append(mean_rgb)
        del obs_df, cropped_img  

    all_rgb_values = np.array(all_rgb_values)
    if all_rgb_values.size == 0:
        raise RuntimeError(
            "Step4: no RGB values were sampled - none of the sampled patches has bins with positive "
            "image coordinates. Check that pxl_row_in_fullres/pxl_col_in_fullres in the tissue "
            "positions file match --image_path (many zeros/NaNs usually mean a mismatched image).")
    global_threshold = np.quantile(all_rgb_values, 0.85)
    print(f"[INFO] Global threshold at 85% quantile: {global_threshold:.2f}")
    del all_rgb_values  

    _step4_output_ids = []
    for patch_id in range(patch_num):
        input_file = os.path.join(input_folder, f"smoothed_{patch_id}.h5ad")
        this_adata = sc.read_h5ad(input_file)
        margin = 10.5  
        this_adata = this_adata[
            (this_adata.obs['pxl_row_in_fullres'] >= margin) &
            (this_adata.obs['pxl_row_in_fullres'] <= img_height - margin) &
            (this_adata.obs['pxl_col_in_fullres'] >= margin) &
            (this_adata.obs['pxl_col_in_fullres'] <= img_width - margin)
        ].copy()
        if this_adata.obs.empty:
            continue

        meta = this_adata.obs.copy()

        row_min = max(0, int(meta['pxl_row_in_fullres'].min() - 100))
        row_max = min(img_height, int(meta['pxl_row_in_fullres'].max() + 100))
        col_min = max(0, int(meta['pxl_col_in_fullres'].min() - 100))
        col_max = min(img_width, int(meta['pxl_col_in_fullres'].max() + 100))
        bbox = [col_min, row_min, col_max, row_max]

        cropped_img = read_window(row_min, row_max, col_min, col_max)
        meta['pxl_row_in_fullres_adj'] = meta['pxl_row_in_fullres'] - row_min
        meta['pxl_col_in_fullres_adj'] = meta['pxl_col_in_fullres'] - col_min
        meta['pxl_row'] = np.floor(meta['pxl_row_in_fullres_adj']) + 0.5
        meta['pxl_col'] = np.floor(meta['pxl_col_in_fullres_adj']) + 0.5
        meta['row_start'] = (meta['pxl_row'] - square_size/2).astype(int)
        meta['row_end'] = (meta['pxl_row'] + square_size/2).astype(int)
        meta['col_start'] = (meta['pxl_col'] - square_size/2).astype(int)
        meta['col_end'] = (meta['pxl_col'] + square_size/2).astype(int)

        patches = [
            cropped_img[row_start:row_end, col_start:col_end]
            for row_start, row_end, col_start, col_end in zip(
                meta['row_start'], meta['row_end'], meta['col_start'], meta['col_end']
            )
        ]

        all_means = np.array([np.mean(patch, axis=(0, 1)) for patch in patches])
        this_adata.obs['mean_R'] = all_means[:, 0]
        this_adata.obs['mean_G'] = all_means[:, 1]
        this_adata.obs['mean_B'] = all_means[:, 2]
        this_adata.obs['mean_RGB'] = this_adata.obs['mean_R'] + this_adata.obs['mean_G'] + this_adata.obs['mean_B']
        this_adata.obs['RGB_filter'] = np.where(this_adata.obs['mean_RGB'] < global_threshold, 'keep', 'remove')
        if (this_adata.obs['RGB_filter'] == 'keep').sum() == 0:
            continue

        this_adata[this_adata.obs['RGB_filter'] == 'keep'].write_h5ad(os.path.join(args.base_dir, "patch", "filtered_file", f"filtered_{patch_id}.h5ad"))
        keep_indices.extend(this_adata.obs_names[this_adata.obs['RGB_filter'] == 'keep'].tolist())

        ## remove corresponding image patches
        meta = this_adata[this_adata.obs['RGB_filter'] == 'keep'].obs.copy()
        row_min = max(int(meta['pxl_row_in_fullres'].min() - 100), 0)
        row_max = int(meta['pxl_row_in_fullres'].max() + 100)
        col_min = max(int(meta['pxl_col_in_fullres'].min() - 100), 0)
        col_max = int(meta['pxl_col_in_fullres'].max() + 100)
        cropped_img = read_window(row_min, row_max, col_min, col_max)
        meta['pxl_row_in_fullres_new'] = meta['pxl_row_in_fullres'] - row_min
        meta['pxl_col_in_fullres_new'] = meta['pxl_col_in_fullres'] - col_min
        meta['pxl_row'] = np.floor(meta['pxl_row_in_fullres_new'])+ 0.5
        meta['pxl_col'] = np.floor(meta['pxl_col_in_fullres_new'])+ 0.5
        meta['row_start'] = (meta['pxl_row'] - 10.5).astype(int)
        meta['row_end'] = (meta['pxl_row'] + 10.5).astype(int)
        meta['col_start'] = (meta['pxl_col'] - 10.5).astype(int)
        meta['col_end'] = (meta['pxl_col'] + 10.5).astype(int)
        patches = [
            cropped_img[row_start:row_end, col_start:col_end]
            for row_start, row_end, col_start, col_end in zip(
                meta['row_start'], meta['row_end'], meta['col_start'], meta['col_end']
            )
        ]
        output_file = os.path.join(args.base_dir, "patch", "filtered_file", f"{patch_id}_patches.pkl")
        with open(output_file, 'wb') as f:
            pickle.dump(patches, f)
        _step4_output_ids.append(int(patch_id))
        del this_adata, meta, all_means, patches, cropped_img 
    if not _step4_output_ids:
        raise RuntimeError("Step4: no filtered patches were produced; refusing to train Step5 on empty input")
    atomic_write_json({'patch_ids': _step4_output_ids}, step4_manifest_path)
    write_cache_marker(step4_marker_path, STEP4_CACHE_VERSION)
else:
    print("Step4: Skipped. Loaded results from cache.")


# Step5 训练细胞分割模型
if not step5finish:
    print("Step5: Train cell segmentation model...")
    adata.obs['pred_labels'] = 'outcell'
    # 同时保存表达通道(z_x)、图像通道(z_y)、联合(z_joint)的判别结果
    adata.obs['pred_labels_x'] = 'outcell'   # 表达通道 incell/outcell
    adata.obs['pred_labels_y'] = 'outcell'   # 图像通道 incell/outcell
    adata.obs['pred_score'] = 0.0            # 联合 z_joint 的 incell 分数
    adata.obs['pred_score_x'] = 0.0          # 表达通道 incell 分数
    adata.obs['pred_score_y'] = 0.0          # 图像通道 incell 分数
    ### init model
    model_x = Exp_Autoencoder(adata.shape[1],128).to(device)
    model_y = Img_AutoEncoderModel().to(device)
    # Pretrained weights were checked by check_inputs(): both paths are given
    # (or neither), the files load, and model_x matches this gene panel.
    use_pretrained = bool(args.model_x_path)
    if use_pretrained:
        model_x.load_state_dict(torch.load(args.model_x_path, map_location=device, weights_only=True))
        model_y.load_state_dict(torch.load(args.model_y_path, map_location=device, weights_only=True))
        model_x.eval(); model_y.eval()
        print(f"Step5: Loaded pretrained models, skip training.\n"
              f"  model_x: {args.model_x_path}\n  model_y: {args.model_y_path}")
    ### train model with reproducible random patch order
    _step5_rng = random.Random(args.random_seed + 5)
    for _patch_rank, patch_id in enumerate(_step5_rng.sample(range(patch_num), k=patch_num), start=1):
        input_path = os.path.join(args.base_dir, "patch", "filtered_file", f"filtered_{patch_id}.h5ad")
        image_pkl_path = os.path.join(args.base_dir, "patch", "filtered_file", f"{patch_id}_patches.pkl")
        if not (os.path.exists(input_path) and os.path.exists(image_pkl_path)):
            continue
        print(f"Step5: patch {_patch_rank}/{patch_num} (id {patch_id})", flush=True)
        thisadata = sc.read_h5ad(input_path)
        meta = thisadata.obs.copy()
        cat = meta['barcode_category'].copy()
        cat_original = cat.copy()

        # only add categories that do not yet exist
        need_cats = [c for c in ['nucleus', 'far', 'other'] if c not in cat.cat.categories]
        if len(need_cats) > 0:
            cat = cat.cat.add_categories(need_cats)

        cat.loc[cat == 'neighbor1'] = 'nucleus'
        cat.loc[cat.isin(['neighbor4', 'neighbor5', 'neighbor6', 'neighbor7', 'neighbor8'])] = 'far'
        cat.loc[~cat.isin(['nucleus', 'far'])] = 'other'

        if len(np.unique(cat)) <= 1:
            print(f"Skipping patch {patch_id} due to insufficient category diversity.")
            # 无模型判别: cat=='nucleus' 或 id非空(StarDist核) 算 incell, 其余 outcell
            lab = np.where((cat.values == 'nucleus') | thisadata.obs['id'].notna().values,
                           'incell', 'outcell')
            adata.obs.loc[thisadata.obs.index, 'pred_labels'] = lab
            idx_in = thisadata.obs.index[lab == 'incell']
            adata.obs.loc[idx_in, 'pred_labels_x'] = 'incell'
            adata.obs.loc[idx_in, 'pred_labels_y'] = 'incell'
            adata.obs.loc[idx_in, 'pred_score_x'] = 1.0
            adata.obs.loc[idx_in, 'pred_score_y'] = 1.0
            adata.obs.loc[idx_in, 'pred_score'] = 1.0
            continue

        exprmat = thisadata.layers['smooth'].toarray()
        thisadata.obs['total_counts_smooth'] = exprmat.sum(axis=1)
        # 内存优化: 原地做 log10(1+x), 复用同一块内存, 省掉 (1+exprmat) 和 log10(...) 两份稠密拷贝
        np.log1p(exprmat, out=exprmat)
        exprmat /= np.log(10.0)
        X = exprmat
        Y = load_and_preprocess_data(image_pkl_path)

        ### train and detect
        if not use_pretrained:
            model_x, model_y = train_joint_autoencoder_dataloader(X, Y, cat, model_x, model_y)
        model_x.eval()
        model_y.eval()
        z_x, z_y, z_joint = ModelEval(model_x, model_y, X, Y)

        # 三个通道各自判别: joint / 表达 z_x / 图像 z_y
        pred_labels,   score   = predict_labels(z_joint, cat)
        pred_labels_x, score_x = predict_labels(z_x, cat)
        pred_labels_y, score_y = predict_labels(z_y, cat)

        # joint -> 现有 pred_labels (nucleus->incell, 其余->outcell, 核bin强制incell)
        thisadata.obs.loc[pred_labels == 'nucleus', 'pred_labels'] = 'incell'
        thisadata.obs.loc[thisadata.obs['pred_labels'] != 'incell', 'pred_labels'] = 'outcell'
        thisadata.obs.loc[thisadata.obs['id'].notna(), 'pred_labels'] = 'incell'
        adata.obs.loc[thisadata.obs.index, 'pred_labels'] = thisadata.obs['pred_labels']

        # 表达通道 z_x
        labx = np.where(pred_labels_x == 'nucleus', 'incell', 'outcell')
        labx = pd.Series(labx, index=thisadata.obs.index)
        labx[thisadata.obs['id'].notna().values] = 'incell'   # 核bin强制incell,与joint一致
        adata.obs.loc[thisadata.obs.index, 'pred_labels_x'] = labx.values
        adata.obs.loc[thisadata.obs.index, 'pred_score_x'] = np.asarray(score_x, dtype=float)

        # 图像通道 z_y
        laby = np.where(pred_labels_y == 'nucleus', 'incell', 'outcell')
        laby = pd.Series(laby, index=thisadata.obs.index)
        laby[thisadata.obs['id'].notna().values] = 'incell'
        adata.obs.loc[thisadata.obs.index, 'pred_labels_y'] = laby.values
        adata.obs.loc[thisadata.obs.index, 'pred_score_y'] = np.asarray(score_y, dtype=float)

        # joint 分数也存下来,便于阈值分析
        adata.obs.loc[thisadata.obs.index, 'pred_score'] = np.asarray(score, dtype=float)
        
    if not use_pretrained:
        model_x_path = os.path.join(args.base_dir, "patch", "step_results", "model_x.pth")
        model_y_path = os.path.join(args.base_dir, "patch", "step_results", "model_y.pth")
        torch.save(model_x.state_dict(), model_x_path)
        torch.save(model_y.state_dict(), model_y_path)
    atomic_write_h5ad(adata, step5_path)
    write_cache_marker(step5_version_path, STEP5_CACHE_VERSION)
else:
    print("Step5: Skipped. Loaded results from cache.")
    adata = sc.read_h5ad(step5_path)


# Step6 细胞分割
if not step6finish:
    print("Step6: Start cell segmentation...")
    _pred_values = set(adata.obs['pred_labels'].astype(str).unique())
    _bad_pred_values = _pred_values.difference({'incell', 'outcell'})
    if _bad_pred_values:
        raise RuntimeError(
            "Step6: adata_step5.h5ad contains legacy pred_labels values "
            f"{sorted(_bad_pred_values)}. Delete/rebuild the Step5 cache before continuing."
        )
    nucleus_expr, nucleus_coord = get_nucleus_info()
    unknown_barcode = adata.obs_names[
        (adata.obs['pred_labels'].astype(str) == 'incell')
        & (adata.obs['barcode_category'].astype(str) != 'nucleus')
    ]
    matched_nucleus_ids = match_nucleus_to_barcode(
        unknown_barcode,
        nucleus_expr,
        nucleus_coord,
        max_dist=args.max_radius,
        seed_group_col='id',
        allow_zero_expression=True,
    )
    adata.obs['matched_nucleus_id'] = 'None'
    adata.obs.loc[unknown_barcode, 'matched_nucleus_id'] = matched_nucleus_ids
    adata.obs['cell_id'] = adata.obs['matched_nucleus_id'] ## 这里cellid是最终的细胞ID记录
    adata.obs.loc[adata.obs['barcode_category'] == 'nucleus', 'cell_id'] = adata.obs.loc[adata.obs['barcode_category'] == 'nucleus', 'id']
    _nucleus_seed = adata.obs['barcode_category'].astype(str).values == 'nucleus'
    _seed_owner_ok = (
        adata.obs['cell_id'].astype(str).to_numpy()[_nucleus_seed]
        == adata.obs['id'].astype(str).to_numpy()[_nucleus_seed]
    )
    if not _seed_owner_ok.all():
        raise RuntimeError("Step6 invariant failed: one or more nucleus bins lost their own nucleus ID")

    # Write atomically, then publish the version marker.  A pre-fix Step6 cache
    # has no matching marker and is therefore never silently reused.
    atomic_write_h5ad(adata, step6_path)
    write_cache_marker(step6_version_path, STEP6_CACHE_VERSION)
else:
    print("Step6: Skipped. Loaded results from cache.")
    adata = sc.read_h5ad(step6_path)


# Step7 找无核细胞并且做好分割
adata.obs['cell_id'] = adata.obs['cell_id'].astype(str)
detect_cell_region_no_nucleus()

# 统计检测到的无核细胞(ID_new_*)
_ids = adata.obs['cell_id'].astype(str)
_new_mask = _ids.str.startswith('ID_new_')
_n_new_cells = _ids[_new_mask].nunique()
_n_new_bins = int(_new_mask.sum())
print(f"Step7: detected {_n_new_cells} candidate nucleus-invisible cells ({_n_new_bins} bins)")

adata.obs['cell_id'] = fill_cell()

# fill_cell 连通域整理后再统计一次(最终数)。有核状态按最终
# cell_id 是否仍拥有自己的 StarDist nucleus bin 判定，不再按 ID 前缀猜测。
_ids = adata.obs['cell_id'].astype(str)
_new_mask = _ids.str.startswith('ID_new_')
_n_new_cells = _ids[_new_mask].nunique()
_n_new_bins = int(_new_mask.sum())
_nucleus_bin = adata.obs['barcode_category'].astype(str).values == 'nucleus'
_id_values = adata.obs['id'].astype(str).to_numpy()
_cell_values = _ids.to_numpy()
_owned_nucleus = _nucleus_bin & (_cell_values == _id_values)
_foreign_nucleus = _nucleus_bin & (_cell_values != _id_values)
if _foreign_nucleus.any():
    raise RuntimeError(
        "Step7 invariant failed: "
        f"{int(_foreign_nucleus.sum())} nucleus bins were deleted or assigned to another cell"
    )
_assigned_cells = pd.Index(pd.unique(_cell_values[_cell_values != 'None']))
_nucleated_cells = pd.Index(pd.unique(_cell_values[_owned_nucleus]))
_n_nucleated = len(_nucleated_cells)
_n_anucleated_actual = len(_assigned_cells.difference(_nucleated_cells))
print(f"Step7: after hole filling, {_n_new_cells} nucleus-invisible cells ({_n_new_bins} bins)")
print(f"Step7: final cells: {_n_nucleated} with a nucleus, "
      f"{_n_anucleated_actual} nucleus-invisible "
      f"({_n_anucleated_actual / max(len(_assigned_cells), 1):.1%} of all cells)")

# Equal-area 2-µm bins give a direct, internally consistent nucleus/cell area
# proxy. Store it so a near-0%/near-80% distribution can be audited without
# relying on plotting-square size or ID prefixes.
_assigned_bin = _cell_values != 'None'
_cell_qc = pd.DataFrame({
    'cell_id': _cell_values[_assigned_bin],
    'nucleus_bin': _owned_nucleus[_assigned_bin].astype(np.int64),
})
_cell_qc = _cell_qc.groupby('cell_id', sort=False).agg(
    total_bins=('nucleus_bin', 'size'),
    nucleus_bins=('nucleus_bin', 'sum'),
)
_cell_qc['nucleus_bin_fraction'] = (
    _cell_qc['nucleus_bins'] / _cell_qc['total_bins']
)
_cell_qc['has_owned_nucleus'] = _cell_qc['nucleus_bins'] > 0
_nuc_frac = _cell_qc.loc[_cell_qc['has_owned_nucleus'], 'nucleus_bin_fraction']
if not _nuc_frac.empty:
    _q = _nuc_frac.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    print(
        "Step7 QC: fraction of nucleus bins per nucleated cell: "
        f"p10={_q.loc[0.1]:.1%}, p25={_q.loc[0.25]:.1%}, "
        f"median={_q.loc[0.5]:.1%}, p75={_q.loc[0.75]:.1%}, "
        f"p90={_q.loc[0.9]:.1%}"
    )

### output
sc_adata = get_inferred_cell_info()
sc_adata.obs = sc_adata.obs.join(_cell_qc, how='left')
_cell_qc.to_csv(os.path.join(args.output_dir, "cell_assignment_qc.csv"))
atomic_write_h5ad(sc_adata, os.path.join(args.output_dir, "final_single_cell_adata.h5ad"))
atomic_write_h5ad(adata, os.path.join(args.output_dir, "final_spatial_adata.h5ad"))

_elapsed = int(time.time() - RUN_START_TIME)
print("")
print("=" * 72)
print(f"MABLE finished in {_elapsed // 3600}h {(_elapsed % 3600) // 60}m {_elapsed % 60}s.")
print(f"  cells          : {sc_adata.n_obs:,} ({_n_nucleated:,} with a nucleus, "
      f"{_n_anucleated_actual:,} nucleus-invisible)")
print(f"  assigned bins  : {int(_assigned_bin.sum()):,} of {adata.n_obs:,}")
print("  results in     : " + os.path.abspath(args.output_dir))
print("    final_single_cell_adata.h5ad  cell x gene matrix")
print("    final_spatial_adata.h5ad      bin x gene matrix with obs['cell_id']")
print("    cell_assignment_qc.csv        per-cell bin counts and nucleus fraction")
print("  checkpoints in : " + os.path.abspath(os.path.join(patch_dir, "step_results")))
print("=" * 72)
