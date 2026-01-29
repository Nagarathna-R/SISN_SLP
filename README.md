# SISN - Skeleton Normalization Tool

A Python tool for normalizing 3D skeleton data to ensure consistency across motion capture or pose estimation datasets. This tool standardizes skeleton joint positions, bone lengths, and alignments to create uniform skeleton representations suitable for machine learning and computer vision applications.

## Overview

SISN processes skeleton sequence data by:

- **Aligning** all skeletons to a common reference point (neck joint)
- **Standardizing** bone lengths across the dataset
- **Anchoring** key joints to fixed positions
- **Synchronizing** dependent joint positions
- **Normalizing** head position relative to neck

This normalization ensures that skeleton data from different sources, capture sessions, or subjects can be directly compared and used together in downstream tasks.



## Requirements

- Python 3.10+
- NumPy


## Installation

1. Clone the repository:

```bash
git clone https://github.com/Nagarathna-R/SISN.git
cd SISN
```

2. Install dependencies:

```bash
pip install numpy
```

3. Prepare your input data in the `input_skeletons` folder

## Usage

### Basic Usage

```bash
python skeleton_normalizer.py
```

The script will:

1. Read all `.skels` files from the `input_skeletons` folder
2. Compute global statistics across all skeletons
3. Normalize each skeleton based on these statistics
4. Save normalized skeletons to the `output_skeletons` folder

### Configuration

Edit the `main()` function in [skeleton_normalizer.py](skeleton_normalizer.py) to customize:

```python
input_folder = "input_skeletons"    # Input folder path
output_folder = "output_skeletons"  # Output folder path
file_extension = ".skels"           # File extension to process
num_workers = None                  # None for auto (CPU count - 1)
```

## Data Format

### Input Format

Skeleton files (`.skels`) contain space-separated floating-point values representing 3D joint positions:

- Each line represents one skeleton sequence
- Each skeleton frame contains either 150 or 151 values:
  - **150 values**: 50 joints × 3 coordinates (x, y, z)
  - **151 values**: 50 joints × 3 coordinates + 1 marker

Example:

```text
0.06154 -0.20812 0.00105 0.06528 -0.07324 0.00161 -0.06994 -0.02475 ...
```

### Output Format

Normalized skeleton files maintain the same format but with standardized values rounded to the configured precision (default: 5 decimals).


### Visual Examples

![Bone Structure](T_bone.png)

![Orientation Alignment](T_orient.png)

![Symmetry Normalization](T_symmetry.png)



## Citation

If you use this tool in your research, please cite:

```bibtex
@inproceedings{SISN2026,
  author    = {Ragesh, M. and Arjun, K. C. and Niyantarana, T. and Inish, T. and
               Lakshmi, M. Aiswarya and Ravi, Nagarathna and Rajalakshmi, E. and
               Tikmani, Bandana Raj Nandini and Marndi, Ashapurna},
  title     = {{SISN}: Signer-Invariant Skeletal Normalization for Sign Language Production},
  booktitle = {Proceedings of the 2026 National Conference on Communications (NCC)},
  year      = {2026},
  address   = {Hyderabad, India}
}```



