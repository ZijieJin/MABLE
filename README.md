# MABLE: MultimodAl Bin-Level sEgmentation for Visium HD

MABLE reconstructs single cells from **10x Genomics Visium HD** spatial transcriptomics data (2 µm bins) by combining the matched H&E image with bin-level gene expression.

Most existing methods (StarDist, Cellpose, ENACT, SMURF, STIE, …) build cells around nuclei detected in the image. Cells whose nuclei are not visible in the image are therefore lost, even though their transcripts were captured. MABLE:

1. uses image-detected nuclei as anchors,
2. trains a joint **expression + image autoencoder** that labels each bin as *in-cell* or *out-of-cell*,
3. assigns in-cell bins to nearby nuclei by spatial distance and expression similarity, and
4. **recovers nucleus-invisible cells** from local enrichment of transcriptomic signal.

The output is a cell-by-gene `AnnData` ready for standard single-cell and spatial analysis.

---

## Workflow

All steps are in [`codes/AllinOne_v2.py`](codes/AllinOne_v2.py). Each step writes a checkpoint, so an interrupted run resumes where it stopped.

| Step | What it does | Main output (under `<base_dir>/patch/step_results/`) |
|---|---|---|
| **1. Nucleus segmentation** | StarDist (`2D_versatile_he`, prob 0.01 / NMS 0.001 by default) on the full-resolution H&E image. Each 2 µm bin is spatially joined to its nucleus polygon. | `adata_step1.h5ad`, `nucleus_gdf.pkl` |
| **2. Barcode classification** | Each bin is labelled by its Chebyshev distance to the nearest nucleus bin: `nucleus`, `neighbor1` … `neighbor<max_radius>`, or `far`. | `adata_step2.h5ad` |
| **3. Expression smoothing** | The slide is tiled into 300 × 300-bin patches with an 8-bin buffer. Expression is smoothed with weighted concentric neighbourhoods (weights 4/2/1), in parallel over `--n_core` workers. | `adata_step3.h5ad`, `patch/smoothed_file/` |
| **4. Background removal** | Bins in bright, tissue-free areas (mean RGB above the 85th percentile) are removed. A 21 × 21 px image patch is cropped around each remaining bin. | `patch/filtered_file/` |
| **5. Multimodal in-cell model** | An expression autoencoder (genes → 128) and a convolutional image autoencoder (3 × 21 × 21 → 128) are trained jointly. They use reconstruction loss plus a clustering loss on weak labels: `nucleus`/`neighbor1` as in-cell, `neighbor4–8` as background. Bins are called `incell`/`outcell` in the joint, expression-only and image-only latent spaces. | `adata_step5.h5ad`, `model_x.pth`, `model_y.pth` |
| **6. Bin-to-nucleus assignment** | Non-nucleus in-cell bins are matched to a nucleus within `--max_radius`, scored by distance and expression (cosine) similarity. | `adata_step6_part.h5ad` |
| **7. Nucleus-invisible cell recovery** | Unassigned in-cell bins whose smoothed signal is well above the local background are grouped into connected components (4–30 bins) and become new cells (`ID_new_*`). The cell masks are then hole-filled. | final outputs (see below) |

---

## Installation

Tested with Python 3.12. A CUDA or Apple-silicon (MPS) GPU speeds up Step 5 but is not required.

```bash
conda create -n mable python=3.12 -y
conda activate mable
pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) lists minimum versions and the versions the pipeline was tested with.

> StarDist depends on TensorFlow. For GPU builds of TensorFlow and PyTorch, follow the [StarDist](https://github.com/stardist/stardist#installation) and [PyTorch](https://pytorch.org/get-started/locally/) installation notes.

Optional (simulation figures): R with `ggplot2`, `patchwork`, `dplyr`, `tidyr`, `scales`.

---

## Input data

MABLE uses the **2 µm bin** outputs of Space Ranger for Visium HD (`binned_outputs/square_002um/`), plus the full-resolution tissue image:

| Argument | File |
|---|---|
| `--input_h5` | `square_002um/filtered_feature_bc_matrix.h5` |
| `--parquet_path` | `square_002um/spatial/tissue_positions.parquet` |
| `--json_path` | `square_002um/spatial/scalefactors_json.json` |
| `--image_path` | full-resolution H&E image (e.g. `*_tissue_image.btf`) |

---

## Usage

```bash
python codes/AllinOne_v2.py \
    --base_dir   /path/to/run \
    --output_dir /path/to/run/output \
    --input_h5   /path/to/square_002um/filtered_feature_bc_matrix.h5 \
    --json_path  /path/to/square_002um/spatial/scalefactors_json.json \
    --parquet_path /path/to/square_002um/spatial/tissue_positions.parquet \
    --image_path /path/to/tissue_image.btf \
    --n_core 8
```

Before any long-running step starts, the script checks all inputs: that the files exist and have the expected format and columns, that the image is RGB, and that pretrained weights match the data. All problems are reported at once. When the run finishes, it prints a summary with cell counts and the output paths.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--base_dir` | required | Working directory. Intermediate patches and checkpoints go to `<base_dir>/patch/`. |
| `--output_dir` | required | Directory for the final results. |
| `--input_h5` | required | Visium HD 2 µm filtered feature-barcode matrix (`.h5`). |
| `--json_path` | required | `scalefactors_json.json`. |
| `--parquet_path` | required | `tissue_positions.parquet`. |
| `--image_path` | required | Full-resolution H&E image. |
| `--n_core` | 4 | CPU workers for expression smoothing. |
| `--max_radius` | 4 | Maximum distance (in bins) from a nucleus for bin classification and bin-to-nucleus matching. |
| `--model_x_path` / `--model_y_path` | `""` | Pretrained expression / image autoencoder weights. Give both or neither; with both, Step 5 skips training and only predicts. |
| `--stardist_prob_thresh` | 0.01 | StarDist probability threshold. The low value keeps faint nuclei; pass a higher value for more conservative detection. |
| `--stardist_nms_thresh` | 0.001 | StarDist non-maximum-suppression threshold. |
| `--random_seed` | 0 | Seed for patch sampling and model training. |
| `--log_every` | 10 | Print Step 5 training metrics every N epochs; `0` prints only the early-stopping summary. |

### Using the pretrained weights

The repository ships pretrained weights (`model_x_*.pth` for expression, `model_y_*.pth` for image; the number in the file name is the training seed):

```bash
python codes/AllinOne_v2.py ... \
    --model_x_path model_x_0_0121.pth \
    --model_y_path model_y_0_0121.pth
```

`model_x` has one input per gene, so it only works with data that has the **same gene panel** in the same order (the shipped weights expect the 18,085-gene Visium HD human probe set). The script stops with a clear message if the gene count does not match. For other panels or species, train from scratch by leaving these arguments out.

### Caching and re-running

Steps 1–6 write a versioned checkpoint to `<base_dir>/patch/step_results/`. Steps whose checkpoints are valid are skipped on the next run. A changed input file or cache version recomputes that step and all later steps. To force a full rerun, delete `<base_dir>/patch/`.

### Memory and disk

- **Image**: Steps 1 and 4 read the H&E image block by block (via `zarr`), so the full-resolution image is never held in memory as a whole. If `zarr` cannot open the image, the script falls back to loading it fully and says so.
- **Expression**: memory for the expression steps grows with the number of 2 µm bins. Step 3 holds the whole bin × gene matrix plus one patch per worker; lower `--n_core` if memory runs out.
- **Disk**: `<base_dir>/patch/` stores patch-level copies of the data and a small image patch for every bin, and can be several times the size of the input. It can be deleted once the final outputs are written; a rerun then starts from Step 1.

---

## Output

Written to `--output_dir`:

| File | Content |
|---|---|
| `final_single_cell_adata.h5ad` | **Cell × gene** matrix (summed bin counts per cell). `obs` holds the cell centroid (`array_row`, `array_col`), `total_bins`, `nucleus_bins`, `nucleus_bin_fraction` and `has_owned_nucleus`. |
| `final_spatial_adata.h5ad` | **Bin × gene** matrix. Key `obs` columns: `cell_id` (cell assignment; `ID_*` = nucleated, `ID_new_*` = nucleus-invisible, `None` = unassigned), `barcode_category`, `pred_labels` / `pred_labels_x` / `pred_labels_y` (joint / expression / image in-cell calls) and `pred_score*`. |
| `cell_assignment_qc.csv` | Per-cell QC: bin count and nucleus-bin fraction. |

The nucleus polygons from StarDist are in `<base_dir>/patch/step_results/nucleus_gdf.pkl` (a GeoPandas `GeoDataFrame`).

---

## Visualization and simulation

- [`codes/AllinOne_Visulaize.py`](codes/AllinOne_Visulaize.py) draws nucleus outlines and the bins assigned to each cell on top of the H&E image. Edit the paths at the top of the script (`h5ad_path`, `img_path`, `gdf_pkl_path`, `output_dir`) before running it.
- [`codes/Simulation/sim_nucleus_invisible.py`](codes/Simulation/sim_nucleus_invisible.py) is the **nucleus-invisible recovery benchmark**. It hides a fraction of detected nuclei in a Step 6 checkpoint, reruns Step 7, and measures how many hidden cells are recovered:

  ```bash
  python codes/Simulation/sim_nucleus_invisible.py \
      --step6_path /path/to/run/patch/step_results/adata_step6_part.h5ad \
      --out_dir    data/Simulation
  ```

- [`codes/Simulation/make_fig2.R`](codes/Simulation/make_fig2.R) plots the recovery results (cell- and bin-level recovery against hidden fraction and overlap threshold). Example results are in [`data/Simulation/`](data/Simulation/).

  ```bash
  Rscript codes/Simulation/make_fig2.R
  ```

---

## Repository structure

```
.
├── codes/
│   ├── AllinOne_v2.py              # main MABLE pipeline (Steps 1–7)
│   ├── AllinOne.py                 # previous version, kept for reference
│   ├── AllinOne_Visulaize.py       # overlay of segmentation results on H&E
│   ├── Simulation/                 # nucleus-invisible recovery benchmark + figures
│   └── notuse/                     # legacy step-by-step scripts (not maintained)
├── data/
│   └── Simulation/                 # example simulation results
├── requirements.txt              # Python dependencies
├── model_x_*.pth                   # pretrained expression autoencoder weights
└── model_y_*.pth                   # pretrained image autoencoder weights
```

---

## Citation

If you use MABLE, please cite:

> *MABLE: MultimodAl Bin-Level sEgmentation for cell segmentation in Visium HD spatial transcriptomics.* (manuscript in preparation)

## License

*To be added.*
