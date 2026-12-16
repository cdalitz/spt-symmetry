Scalar Product Transform: Symmetry Scores from Arbitrary Patch Embeddings
=========================================================================

The Scalar Product Transform (SPT) computes scores for C_2 rotational
symmetries, also known as point reflection symmetries, from patch embeddings
as, e.g., computed by Franca or DINO. High scores correspond to symmetry
centers, and, for each potential symmetry center point, the symmetry region is
estimated.

This code implements the algorithm described in the following paper.
Please cite this paper when using the code:

> C. Dalitz, J. Beeker: "Symmetry Detection with Patch Embedding Models
> by Means of a Scalar Product Transform."
> accepted for The International Conference on Computer Vision Theory
> and Applications (VISAPP) (2027)
> https://doi.org/10.48550/arXiv.2611.21363

The implementation supports DINOv3 and Franca. Additional patch embedding models can be integrated through the `ModelExtractor` interface without changing the symmetry detection algorithm. No symmetry-specific model training is required.


System Requirements
-------------------

Numbers in parentheses refer to the version with which we had tested the code.
It should run with newer and (presumably) older versions, too.

 - *Python* (3.10)
 - *Git* Required to install Git-based dependencies, including Franca
 - *CUDA* (12.4) is required for GPU-accelerated PyTorch builds (`+cu124`)
 - *GPU VRAM* (>= 8 GB recommended) for faster Images processing

Note that the GPU packages are only required for faster processing.
Without a GPU, *CPU-fallback* is supported in the code.


Installation
------------

1. Create a virtual environment, e.g. on Linux/macOS with

```bash
python3 -m venv /path/to/py3.xy.venv
source /path/to/py3.xy.venv/bin/activate
```

or in the PowerShell on Windows with

```powershell
python -m venv /path/to/py3.xy.venv
/path/to/py3.xy.venv/Scripts/Activate.ps1
```

2. Install PyTorch

Note that, on Linux, these usually come with the apckaging system and should
be installed with the package manager before creating the virtual environment.

For the original NVIDIA CUDA 12.4 configuration, install the matched versions of PyTorch and torchvision before installing the remaining `requirements.txt`:

```bash
pip3 install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

For a *CPU-only* installation on Linux or Windows, use the CPU wheel index instead:

```bash
pip3 install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

On macOS, follow the platform-specific instructions on the [PyTorch installation page](https://pytorch.org/get-started/previous-versions/).

3. Install the remaining project dependencies

   This command installs Hugging Face `transformers`, `franca` (cloned via Git from `valeoai/Franca`), `matplotlib`, `pandas`, `Pillow`, and numerical utilities:

   ```
   pip3 install -r requirements.txt
   ```

   > **Notes:**
   >  - If `pip` replaces the CUDA build of `torch` with a CPU build during step 3, re-run the installation command from step 2.
   >  - If the given package versions are not available for your python version, replace them in `requirements.txt` with the latest available version.

4. Check the installation

You can check that the main packages can be imported and obtain a report
of the available device with:

```bash
    python3 -c "import torch, torchvision, transformers, pandas, matplotlib; print('PyTorch:', torch.__version__); print('Transformers:', transformers.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

>**Note:** A CPU result is not an error if a CPU-only installation was intended.

5. Download pretrained backbone weights

  - **DINOv3**
    The model and image processor are loaded from Hugging Face with `local_files_only=True`.  They must therefore already be in the local Hugging Face cache.

   ```bash
    hf auth login
    hf download facebook/dinov3-vith16plus-pretrain-lvd1689m
    hf download facebook/dinov3-vits16-pretrain-lvd1689m    #smaller_model
  ```
    
Once the model weights is in the huggingface cache (`~/.cache/huggingface/hub/`), subsequent DINOv3 runs can load it locally.

   - **Franca**
     The repository and LAION weights (`valeoai/Franca`, `franca_vitl14`) are downloaded automatically into `~/.cache/torch/hub/` via `torch.hub.load(...)` on first instantiation. (If you encounter a `state_dict` mismatch in `RASAHead`, see [Troubleshooting](#7-troubleshooting).)
        DINOv3 is selected by default in the code, but you can switch to Franca by modifying this line in `symmetry/extraction.py`:

   ```python
    _extractor: ModelExtractor = FrancaExtractor(use_rasa_head=True)
    PATCH_SIZE = _extractor.PATCH_SIZE
   ```

Project Structure
-----------------

| File  | What it does? | 
| ----- | ------------- | 
| `symmetry/extraction.py` | Model wrappers, patch token extraction, all-but-the-top feature post-processing.| 
| `symmetry/preprocessing.py` | Image loading, centered cropping to multiples of the patch size, and crop offsets. | 
| `symmetry/detection.py` | Scalar-product score maps, region-size search, sub-patch refinement, and single-image detection | 
| `symmetry/groundtruth.py` | Ground-Truth-Annotationen loading (`.symmetries`, `.type`, `categories.csv`)| 
| `symmetry/metrics.py` | Bounding-box geometry and IoU calculation | 
| `symmetry/reporting.py` | Aggregates per-image evaluation records into Hit Rate and mean IoU summary tables. | 
| `symmetry/visualization.py` | Matplotlib score overlays, predicted-region rectangle, and optional annotated centers| 
| `evaluate.py` | Dataset-level evaluation, CSV export, heatmap export, and timing. | 


Example usage
-------------

Run the example script from the `example/` directory:

```bash
cd example
python3 run-spt.py
```

The script loads `car1_1.png` and computes the symmetry heatmap 
using `render_heatmap(...)`. It prints the detected symmetry center 
coordinates, patch radii, and maximum score to the console and 
saves the visualization as `result.png`.


Selecting a backbone model
--------------------------

The active Vision Transformer backbone is selected in 
`symmetry/extraction.py` by instantiating the desired extractor:

```python
_extractor: ModelExtractor = DinoExtractor()  # or FrancaExtractor()
```

The following models are available:

- **`DINOv3`** : Uses `DINOv3s` 
  (`facebook/dinov3-vits16-pretrain-lvd1689m` by default).
  or The model can be changed through the `model_name` attribute to bigger but slower one `DINOv3H` (`dinov3-vith16plus-pretrain-lvd1689m`).
- **`franca_vitl14`** 

The patch size (`PATCH_SIZE`) is automatically obtained from 
the selected extractor.

Adding a new model
------------------

To integrate another Vision Transformer backbone, create a new 
subclass of `ModelExtractor` in `symmetry/extraction.py`.

1. Define `PATCH_SIZE` according to the model's patch size.
2. Implement `get_patch_tokens()` to return only spatial patch 
   tokens, excluding special tokens (e.g., CLS tokens).

   The returned tensor must have the shape `(N, feature_dim)`, where
   `N = (proc_height // PATCH_SIZE) * (proc_width // PATCH_SIZE)`.

3. Select the new extractor at the bottom of `symmetry/extraction.py`.

```python
class CustomExtractor(ModelExtractor):
    PATCH_SIZE = 16

    def __init__(self):
        # Load your model here
        ...

    def get_patch_tokens(self, image, proc_width, proc_height) -> torch.Tensor:
        # Preprocess image, run inference, and return tensor of shape (N, feature_dim)
        ...

_extractor: ModelExtractor = CustomExtractor()
```

Visualization: score overlay and strongest symmetry
---------------------------------------------------

The saved image from `render_heatmap()` contains three elements:

 - *Heatmap*: Warmer colors indicate relatively high symmetry scores,
   while cooler colors indicate lower scores.
   
 - *Cyan rectangle*: The symmetric region with the highest score.
   Its center is the predicted symmetry point.
   
 - *White circles*: Ground-truth centers read from the annotation files
   (if provided), converted automatically to the cropped image coordinates.
   The two wheels may both have high scores, but the detector returns just
   one strongest region. A bright local peak is not an additional detection.


Obtaining coordinates of highest symmetry
-----------------------------------------

The public function that returns the symmetry localtion is:

```python
from symmetry.detection import find_symmetry_point

result = find_symmetry_point(
    "data/600x400/cars/car1_1.png",
    offset_step=4,
    alpha=0.5,
    square_only=True,
)
```

| Parameter | Default in the function | Meaning |
| --------- | ----------------------- | ------- |
| `image_path` | Required | Path to the input image. |
| `offset_step` | `4` | Pixel increment for shifting the patch grid and constructing the output score grid. Smaller increments increase the number of feature extraction passes and runtime. |
| `alpha` | `0.5` | Exponent in the area-dependent score normalization. Larger values penalize large regions more strongly. |
| `square_only` | `False` | If true, only square regions with `rx == ry` are considered; otherwise rectangular regions with independent radii are allowed. |


Howto restrict the search to squares
------------------------------------

Set `square_only=True` to enforce $r_x=r_y$. The restriction concerns the
candidate symmetry region, not the shape of the input image or the resolution
of the patches.

```python
square_result = find_symmetry_point(image_path, square_only=True, alpha=0.5)
assert square_result.rx == square_result.ry
```

Use `square_only=False` for the rectangular search. A rectangular search can
still return a square if this is the best scoring region.

```python
rect_result = find_symmetry_point(image_path, square_only=False, alpha=0.5)
print(rect_result.rx, rect_result.ry)
```

The square restriction reduces the number of candidate radius pairs.
The paper cited above reports that the square configuration with `alpha=0.5`
performed well on the VISAPP evaluation dataset, which is also the currently
enabled default configuration in `evaluate.py`.

For `offset_step` values not dividing the patch size (as with Franca's 14-pixel
patches and a step of 4), the implementation quantizes candidate positions
into output bins using integer division. An offset step of 1 provides finer
localization at a substantially higher computational cost. Use positive steps
and an image sufficiently large to contain candidate regions.


Evaluation
----------

The script `evaluate.py` evaluates the Scalar Product transform on the
VISAPP 2013 symmetry dataset available from https://github.com/cdalitz/symmetry-visapp13.

Before running the evaluation, adjust the following variables in `evaluate.py`:

```python
PROJECT_ROOT = Path("symmetry-visapp13")  # Replace with dataset root directory
OUTPUT_DIR = "evaluateresult"  # Replace with output directory name
```

The evaluation reports:

 - **Hit rate:** Percentage of predictions whose detected center is within 10 pixels of the nearest ground-truth center (default tolerance).
 - **Intersection over Union (IoU):** Overlap between predicted and ground-truth bounding boxes.
 - **Computation time:** Total and average processing time.

To run a smaller evaluation, call `evaluate_all(max_images=5, save_heatmaps=False)` from the `evaluate` module. The `save_csv` argument controls CSV export.

```
============================================================
               count  square a=0.5  rect a=0.5  ...
img_type
detail            77             0.xx           0.xx
normal            78             0.xx           0.xx
============================================================
```

After running the evaluation, the generated results can be found in the directory specified by `OUTPUT_DIR` within the dataset repository (`PROJECT_ROOT`). With the default configuration, look for the directory you have been specified by default its `evaluateresult/`.

Troubleshooting
==================================================================

* **`RuntimeError: Error(s) in loading state_dict for RASAHead: Missing key(s) ... "pre_pos_layers.8.weight"`**

  Known upstream issue in `valeoai/Franca` for the `vitl14` LAION checkpoint with `use_rasa_head=True` (the checkpoint contains 8 `pre_pos_layers` instead of 9). Open `~/.cache/torch/hub/valeoai_Franca_main/franca/hub/backbones.py` and replace:

  ```python
  msg = rasa_head.load_state_dict(rasa_state_dict)
  if len(msg.missing_keys) != 0:
      raise ValueError(...)
  
  ```

  with:

  ```python
  rasa_head.load_state_dict(rasa_state_dict, strict=False)
  ```

  Because this file resides in the local Torch Hub cache rather than this repository, reapply the change if you clear the cache or pass `force_reload=True`.

* **`OSError: We couldn't connect to 'https://huggingface.co'`**

  `DinoExtractor` (and `Dinov2Extractor`) loads weights with `local_files_only=True`. Download the checkpoint first using `hf download <model_name>`.

* **`RuntimeError: shape '[H, W, C]' is invalid for input of size ...`** when adding a custom extractor

  Ensure your `ModelExtractor.get_patch_tokens` implementation removes all non-spatial tokens (`[CLS]` and register tokens) and passes `size={"height": proc_height, "width": proc_width}` with `do_center_crop=False` to the image processor.
* `CUDA out of memory`
Reduce the image resolution or free up GPU memory used by other processes. The algorithm processes images sequentially, so memory usage is limited to one image at a time.

* `No module named 'pandas'`
Run `pip3 install -r requirements.txt` — pandas is included.

* **`torch.cuda.is_available()`** returns **`False`**

  Verify that your installed PyTorch wheel matches CUDA 12.4 by re-running the PyTorch installation command from section [Installation](#Installation).


Authors & Copyright
-------------------

Copyright (C) 2026 by Jan Beeker and Christoph Dalitz.
Institute for Pattern Recognition  
Niederrhein University of Applied Sciences  
Krefeld, Germany

Licensed under the [GNU GPL v3.0](LICENSE). 
Attribution is to be made by citing the following paper:

> C. Dalitz, J. Beeker: "Symmetry Detection with Patch Embedding Models
> by Means of a Scalar Product Transform."
> accepted for The International Conference on Computer Vision Theory
> and Applications (VISAPP) (2027)
> https://doi.org/10.48550/arXiv.2611.21363
