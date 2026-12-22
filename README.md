# VF-FruitRecon: Integrating vision foundation models for tomato fruit 3D reconstruction and size estimation

*Computers and Electronics in Agriculture*, Volume 257, February 2027, Article 112633

[Read the paper](https://doi.org/10.1016/j.compag.2026.112633) · [Watch the field demo](https://drive.google.com/file/d/1Z6uGSloe_SH0hq3GM01MqqonCpsKdbXt/view?usp=sharing) · [Download the greenhouse dataset](https://data.mendeley.com/datasets/wsbmbkkbt4/1) · [Cite the paper](#citation)

VF-FruitRecon estimates tomato diameter from rectified stereo images without task-specific training. Grounded-SAM segments individual tomatoes in the left image. FoundationStereo estimates disparity from the stereo pair, and SAM 3D Objects reconstructs a mesh for each fruit.

## Field demo

[Watch VF-FruitRecon output on field images (Google Drive)](https://drive.google.com/file/d/1Z6uGSloe_SH0hq3GM01MqqonCpsKdbXt/view?usp=sharing)

This video shows qualitative results on field images. The field images and results were outside the scope of the published study.

## Installation

Run the following commands from the repository root with Conda, Git, a CUDA development environment, and `dos2unix` installed.

```bash
git submodule update --init --recursive
dos2unix setup.sh Grounded-Segment-Anything/grounded-sam-osx/install.sh
bash setup.sh
conda activate VF-FruitRecon
python -m pip install timm==1.0.24
```

Initializing the submodules first lets you normalize both installer scripts on Windows or WSL checkouts. Run the final command after setup because the Recognize Anything installer can pin `timm` to 0.4.12. FoundationStereo needs the `edgenext_small` model available in 1.0.24.

## Model checkpoints

Download the [GroundingDINO Swin-T](https://github.com/IDEA-Research/Grounded-Segment-Anything), [SAM-HQ ViT-H](https://github.com/SysCV/sam-hq), and [FoundationStereo](https://github.com/NVlabs/FoundationStereo) weights. Use the matching FoundationStereo `cfg.yaml` and `model_best_bp2.pth` from the same checkpoint folder (tested with `11-33-40`).

For SAM 3D Objects, [request access on Hugging Face](https://huggingface.co/facebook/sam-3d-objects) and follow the [checkpoint download instructions](https://github.com/facebookresearch/sam-3d-objects/blob/81a82373a3a7f4cbb00bd5b32aaf6b4d0f659ddd/doc/setup.md). If you already have `checkpoints/hf/pipeline.yaml`, skip the download. Link the **entire folder** from the repository root so the relative paths in the configuration resolve without copying the weights.

```bash
mkdir -p model_checkpoints
ln -sT ../checkpoints/hf model_checkpoints/SAM3D
```

If you downloaded inside the submodule, replace `../checkpoints/hf` with `../sam-3d-objects/checkpoints/hf`. Skip the link if `model_checkpoints/SAM3D/pipeline.yaml` already exists.

The default configuration in [VF_FruitRecon_directory.py](VF_FruitRecon_directory.py) expects the following files. Keep the SAM 3D weights referenced by `pipeline.yaml` alongside the configuration in their original directory structure.

```text
model_checkpoints/
├── GSAM/
│   ├── groundingdino_swint_ogc.pth
│   └── sam_hq_vit_h.pth
├── FS/
│   ├── cfg.yaml
│   └── model_best_bp2.pth
└── SAM3D/
    ├── pipeline.yaml
    └── ... (referenced YAML and checkpoint files)
```

## Check the environment

With the Conda environment active, check that PyTorch can access the GPU and that GroundingDINO's compiled extension is available in this checkout.

```bash
(cd Grounded-Segment-Anything/GroundingDINO && python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; from groundingdino import _C; print(_C.__file__)')
```

If the extension is missing (for example, after restoring the submodules while reusing an existing environment), rebuild it from the repository root and repeat the check.

```bash
(cd Grounded-Segment-Anything/GroundingDINO && python setup.py build_ext --inplace)
```

## Reconstruct the sample tomatoes

The repository includes two stereo pairs in `sample_image/left/` and `sample_image/right/`. On Linux, create links once so the script can find them at its default paths.

```bash
ln -s left sample_image/l
ln -s right sample_image/r
python VF_FruitRecon_directory.py
```

The first run may download additional model weights, including `Ruicheng/moge-vitl`. Reconstruction processes each detected fruit separately, so even one stereo pair can take several minutes.

| Output directory | Files |
| --- | --- |
| `hq_swint/sam3d_inputs/<image>/` | Numbered mask PNGs and the stereo disparity map `disp.tiff` |
| `hq_swint/sam3d_outputs/<image>/` | One `mesh_<mask_id>.ply` per reconstructed fruit and a rotating view of the scene in `render.gif` |

The SAM 3D stage skips an image if its output directory already exists, even after an interrupted export. To retry, move that image's output directory outside `sam3d_outputs/` before rerunning the script.

For your own rectified images, set `leftimages_dir` and `rightimages_dir` in the script. The script pairs files by sorted filename, so check that both folders contain the same number of images in corresponding order. Update `Baseline` (meters), `focallength` (pixels), and the camera matrix `K` for your stereo camera.

## Greenhouse dataset and evaluation

Download the full 50-image greenhouse dataset from [Mendeley Data](https://data.mendeley.com/datasets/wsbmbkkbt4/1) or [Box](https://cornell.box.com/s/ky38g6ic3tu1jg2ua3k5xb9yr673uzol). The bundled sample pairs support reconstruction alone. Evaluation also requires the ground-truth masks and measured diameters.

Run reconstruction on the full dataset, place the annotation folders under `sample_image/gt_mask/`, and run these scripts in order. If you change `run_name` during reconstruction, use the same value for `run_type` in all three scripts.

1. `python mask_quality.py` computes intersection over union (IoU) and matches predicted masks to annotations. The `*_masked.png` files mark blacked-out regions to exclude from evaluation.
2. `python SizeEstimate.py` estimates fruit size from the reconstructed meshes and baseline methods, then matches estimates to measurements in [row_1_2_size_matching.csv](row_1_2_size_matching.csv).
3. `python plot_results.py` generates the analysis for Fig. 9(d). The reported mean absolute error is 0.33 cm. Results may vary slightly across machines because SAM 3D Objects uses a generative model.

## Citation

```bibtex
@article{li2027vffruitrecon,
  author  = {Li, Xingjian and Xie, Pengyao and He, Weilong and Kaczmar, Nicholas and Mattson, Neil and Xiang, Lirong},
  title   = {{VF-FruitRecon}: Integrating vision foundation models for tomato fruit {3D} reconstruction and size estimation},
  journal = {Computers and Electronics in Agriculture},
  volume  = {257},
  pages   = {112633},
  year    = {2027},
  doi     = {10.1016/j.compag.2026.112633}
}
```
