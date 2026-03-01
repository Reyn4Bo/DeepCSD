# Deep Constrained Spherical Deconvolution (Deep CSD)

Robust Fiber ODF Estimation Using Deep Constrained Spherical Deconvolution for Diffusion MRI.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training
```bash
python scripts/train.py --config configs/hcp.yaml
python scripts/train.py --config configs/masivar.yaml
python scripts/train.py --config configs/blsa.yaml
```

### Inference
```bash
python scripts/inference.py --config configs/hcp.yaml --checkpoint checkpoints/best.pth --input /path/to/dwi.nii.gz
```

### Evaluation
```bash
python scripts/evaluate.py --config configs/hcp.yaml --checkpoint checkpoints/best.pth
```

### Downstream Connectome Analysis
```bash
python scripts/connectome_analysis.py --fodf_dir /path/to/fodfs --atlas desikan_killiany --output results/
```

## Project Structure
```
deep_csd/
├── configs/          # YAML config files
├── data/             # Dataset and dataloader
├── models/           # Network architecture
├── utils/            # Utilities (metrics, SH, visualization)
├── scripts/          # Training, inference, evaluation scripts
├── requirements.txt
└── README.md
```

## Datasets
- [HCP Young Adults](https://www.humanconnectome.org/study/hcp-young-adult)
- [MASiVar](https://openneuro.org/datasets/ds003416)
- [BLSA](https://www.blsa.nih.gov/)
# DeepCSD
