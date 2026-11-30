# Coding Style Guide for Agents

This file describes **how Tommy writes code**. Any agent writing or editing Python in this
repository should copy these conventions exactly so new code looks like Tommy wrote it.
The most up to date examples of this style are `src/transforms/transform_objects.py` and
`src/transforms/gj_membrane.py`. When in doubt, match those files.

---

## 1. Script header

Every script starts with a triple-quoted module docstring containing, in this order:

1. The script title (a short sentence describing what the script does)
2. Author name: `Tommy Tang`
3. The date, written out as `Last Updated: <Month> <Day>, <Year>` (use today's date when you
   create or modify the file)
4. (Optional) a `Note:` line for caveats or TODOs

```python
"""
Analyze neuron-specific gap junction expression and neuron-neuron gap junction 
connectivity in C. elegans nerve ring.
Tommy Tang
Last Updated: March 5, 2025
"""
```

```python
"""
A class to transform volumes, masks, points and other objects for 2D/3D visualization or quantatitive analysis. 
Tommy Tang
Last Updated: Dec 16th, 2025
Note: I should make a class for transformations encompassing some of these methods.
"""
```

If a script has run requirements, list them as comments directly under the header:

```python
#Requirements:
#Full sections exported from VAST from dataset of interest
```

Jupyter notebooks use the same idea in their first markdown cell:

```markdown
# Gap Junction Connectivity Analysis - Adult
### Feb 18, 2026
### Tommy Tang
This notebook converts the output of the gj_connectivity pipeline and plots it for easier visualization of the data
```

---

## 2. File organization

Organize each file into labeled sections using comment banners. The order is:

1. Header docstring
2. `#Libraries` (or `#LIBRARIES`): third-party and standard imports
3. `#Custom libraries` (or `#Custom Libraries`): imports from this repo's own modules
4. Global constants, each with a comment (e.g. `#Set Global Seed` above `GLOBAL_SEED = 40`)
5. Section banners for each group of code, in capitals: `#DATASETS`, `#FUNCTIONS`,
   `#DEPENDENCY FUNCTIONS`, `#Models and Building Blocks`
6. Classes and functions
7. An `if __name__ == "__main__":` block (or a `main()` function called from it)

```python
#LIBRARIES
from pathlib import Path
import os
import numpy as np
from tqdm import tqdm
import torch

#Custom libraries
from models import UNet, TestDataset, TestDataset3D
from utils import filter_pixels, resize_image, check_output_directory

#FUNCTIONS
def ...
```

Within a section, **functions are ordered alphabetically by name** (see
`transform_objects.py`: `calculate_entity_metrics`, `downsample`, `enlarge`, `filter_labels`,
`generate_mask`, `json_to_volume`, ...). Helper functions that other functions depend on can go in
an earlier `#DEPENDENCY FUNCTIONS` section.

When a class or object used in this file lives in another module, leave a pointer comment
under the matching banner instead of leaving the section out:

```python
#DATASET CLASS
#TrainingDataset from src/models.py

#MODEL CLASS
#Unet from src/models.py
```

Private helpers are prefixed with an underscore (`_ensure_empty_dir`, `_read_image_worker`,
`_membrane_2d`) and may be nested inside the function that uses them.

---

## 3. Type hints

**Every function signature gets type hints for every parameter and for the return value.**

- Use modern built-in syntax: `str | np.ndarray`, `tuple[int, ...]`, `list[int]`,
  `tuple[float, float, float, int, int, int]`. Do not use `typing.Union`/`List`/`Tuple` in new code.
- No space around the colon is the most common form (`array:str|np.ndarray`), but spaced
  forms (`neurons: np.ndarray | str`) also appear. Stay consistent within a file.
- Functions with no return value are annotated `-> None`.
- Optional paths keep a `None` default: `save_path:str=None`.
- Functions that accept data usually accept **either an array or a path to a `.npy` file**,
  hinted as `str|np.ndarray`.
- Nested helpers get type hints too.

```python
def downsample(array:str|np.ndarray, block_size:tuple[int,...], save:bool=True, save_path:str=None) -> np.ndarray:

def move_points_to_junctions(preds:str|np.ndarray, points:str|np.ndarray, max_distance:int=35, three:bool=False, save:bool=True, save_path:str=None) -> tuple[np.ndarray, int, int]:

def get_electrical_connectivity(neuron_membrane_mask: np.ndarray | str, neuron_labels: np.ndarray | str, gj_segmentation: np.ndarray | str, *, contact_connectivity: int = 8, save:bool=True, **save_paths:str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

def check_output_directory(path:str, clear:bool=True) -> None:

def _membrane_2d(img2d: np.ndarray, k_size:int) -> np.ndarray:
```

---

## 4. Docstrings

Every function gets a detailed **NumPy-style** docstring. Use this structure:

1. A one-line summary in the imperative ("Extract ...", "Downsample ...", "Compute ...")
2. A blank line, then one or more paragraphs explaining what the function does and how.
   When the algorithm has stages, list them as numbered steps.
3. `Parameters` with a dashed underline. Each entry is `name : type` on one line (mention
   `optional` and the default, e.g. `default True` or `Default is 1.`), followed by an indented
   description. Mention units, expected shapes like `(Z, Y, X)`, and when a parameter is used.
4. `Returns` with a dashed underline: the type, then an indented description. For tuples,
   name and describe each element.
5. `Raises` (if the function raises)
6. `Notes` for caveats such as memory use, assumptions and what to change for other behavior
7. `Examples` with `>>>` / `...` doctest-style calls using keyword arguments

```python
def extract_membranes(neurons:np.ndarray|str, radius:int=1) -> np.ndarray:
    """
    Extract membrane voxels by dilation and XOR.

    Generates a thin membrane ring around neuron regions by dilating each
    neuron mask and taking the logical XOR between the original mask and
    the dilated mask. Supports both 2D images and 3D volumes. For 3D
    inputs, processing is done independently on each Z-slice (2D slice-wise).

    Parameters
    ----------
    neurons : np.ndarray or str
        2D or 3D neuron mask array with shape (Y, X) or (Z, Y, X).
        If a str filepath is provided, the array is loaded with np.load().
        Non-zero values are treated as neuron foreground.
    radius : int, optional
        Radius of the disk-shaped structuring element used for dilation.
        Larger values produce thicker membrane rings. Default is 1.

    Returns
    -------
    np.ndarray
        uint8 membrane mask with the same shape as `neurons`, where 255
        indicates membrane voxels and 0 indicates non-membrane.

    Raises
    ------
    ValueError
        If `neurons` is not a 2D or 3D array.

    Examples
    --------
    >>> membrane = extract_membranes(neurons=neuron_mask_2d)

    >>> membrane = extract_membranes(
    ...     neurons="/path/to/neuron_volume.npy",
    ...     radius=3
    ... )
    """
```

Tuple returns describe each element:

```python
    Returns
    -------
    tuple[np.ndarray, int, int]
        moved_points : np.ndarray
            A volume (same shape as inputs) containing relocated points.
        total_points : int
            Number of original point voxels detected.
        total_moved_points : int
            Number of original points that were within ``max_distance`` (before de-duplication).

    Notes
    -----
    - Inputs must be 3D arrays and are expected to have the same shape (no explicit shape check).
    - ``distance_transform_edt(..., return_indices=True)`` can be extremely memory-intensive,
      especially in ``three=True`` mode.
```

Small private helpers and class worker methods may use a short one-line docstring:

```python
    def _read_image_worker(self, section):
        """Worker function to read a single section file"""
```

---

## 5. Comments on every logical step

Tommy comments **every logical step** of a function body. Each block of code that does one
thing gets a short comment above it saying what it does. Follow these rules:

- **No space after `#`** for Tommy's own comments: `#Load array`, `#Downsample`,
  `#Save downsampled volume`. (A space after `#` appears in some files but is not the house style.)
- Start with a capital letter and write it as a short imperative phrase.
- Put a blank line between logical blocks. Each block starts with its comment.
- Use inline trailing comments for specific values, units, alternatives, or gotchas.
- Note resource costs where relevant (for example RAM for large volumes).
- For non-obvious logic, use multiple comment lines to explain the reasoning.

```python
    if isinstance(array, str):
        #Load array
        array = np.load(array)
    else:
        array = array
    
    #Structuring element
    if binary_structure is None:
        base = generate_binary_structure(2, 2)
        structure = base[None, :, :]
    else:
        structure = generate_binary_structure(binary_structure[0], binary_structure[1])
    
    #Dilate/enlarge
    array_enlarged = binary_dilation(array, structure=structure, iterations=iterations)
    
    #Convert to uint8 if specified
    array_enlarged = array_enlarged.astype(np.uint8) * 255 if to_uint8 else array_enlarged
    
    #Save enlarged volume
    if save and save_path is not None:
        check_output_directory(Path(save_path).parent, clear=False)
        np.save(save_path, array_enlarged)
        print(f"Array successfully enlarged and saved as {save_path}.")
    
    return array_enlarged
```

Resource notes and inline value comments:

```python
    #Load points and predictions (140GB RAM for 700x10000x10000 volume)
    points = np.load(points) if isinstance(points, str) else points
    preds = np.load(preds) if isinstance(preds, str) else preds
    
    #Check that both inputs are 3 dimensional
    if points.ndim != 3 or preds.ndim != 3:
        raise ValueError(f"Both points and preds must be 3D arrays. Got points.ndim={points.ndim}, preds.ndim={preds.ndim}")
```

```python
        time.sleep(10)  #Wait for 10 seconds before checking again
        A.Normalize(mean=0, std=1), #Specific to the dataset, very important to set these values to the same as training
```

Multi-line reasoning for tricky logic:

```python
        # Gap junction connectivity (adjacency-based, same logic as contactome)
        # A GJ contact pair: two adjacent membrane pixels belonging to different neurons,
        # where at least one of the two pixels is a GJ pixel.
        # This ensures GJ counts are a strict subset of contactome counts.
```

Keyword arguments in long calls (especially config objects) get one comment per argument:

```python
    pipeline = GapJunctionSegmenter(
        #Name of job / Name of final volume output (I recommend model + data + "segmentation volume")
        name="unet_r1x0hn96_sem_dauer_1_s000-850_segmentation_volume",
        #Path to model
        model_path=args.model_path,
        #Whether not model is 3D
        three=args.three,
        #Batch size for inference, default is 8, (usually 32 for 2D, 16 for 3D)
        batch_size=args.batch_size,
    )
```

---

## 6. The `__main__` block

Scripts are run from the command line, and **inputs come from argument parsing (`argparse`)**,
not from hard-coded paths or values in the `__main__` block. Inside `main()`:

- Record the start time first and print the total runtime at the end.
- Parse the arguments, with a `help` string for every argument.
- Number the pipeline steps with comments (`#Step 1: ...`) and print a status line after each one.

```python
def main():
    #Count starting time
    start_time = time.time()
    
    #Parse command line arguments
    parser = argparse.ArgumentParser(description="Split, predict and stitch volumetric pipeline for gap junction segmentation.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model checkpoint (.pt file)")
    parser.add_argument("--sections_dir", type=str, required=True, help="Path to full sections exported from VAST")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for inference (usually 32 for 2D, 16 for 3D)")
    parser.add_argument("--three", action="store_true", help="Use 3D model if set")
    args = parser.parse_args()
    
    #Step 0: Create pipeline from parsed arguments
    pipeline = GapJunctionSegmenter(...)
    
    #Step 1: Split Slices -> Tiles
    pipeline.create_dataset()
    print("Dataset created with tiles in:", pipeline.tiles)
    print()
    
    #Step 2: Run inference on tiles -> Get masks
    pipeline.run_inference()
    print("Inference completed with predictions in:", pipeline.pred)
    print()
    
    #Count ending time
    end_time = time.time()
    print(f"GJS Pipeline completed in: {(end_time - start_time) / 3600:.2f} hours")

if __name__ == "__main__":
    main()
```

---

## Checklist for every new function or script

- [ ] Header docstring with title, `Tommy Tang`, and `Last Updated: <date>`
- [ ] `#Libraries` / `#Custom libraries` / `#FUNCTIONS` section banners
- [ ] Functions in alphabetical order within their section
- [ ] Type hints on every parameter and the return value (`-> None` when nothing is returned)
- [ ] NumPy-style docstring with summary, description, Parameters, Returns (and Raises/Notes/Examples where relevant)
- [ ] A `#Comment` (no space after `#`) above every logical step
- [ ] Script inputs come from `argparse` in `main()`, not hard-coded values
