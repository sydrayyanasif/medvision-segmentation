# Segmenting synthetic phantoms

[**Open live demo**](https://sydrayyanasif.github.io/medvision-segmentation/) · [Watch the walkthrough](https://sydrayyanasif.github.io/media/medvision-segmentation.mp4)

Select a thumbnail and compare the predictions with the target. Adjust opacity, highlight false positives and false negatives, and export case metrics as CSV. This synthetic experiment is for education only.

![Four segmentation views with mask and error overlays](docs/preview.png)

How do thresholding, U-Net and gated skip connections compare when object contrast changes?

Mean Dice over 32 held-out **synthetic** cases was **0.966** for U-Net, **0.944** for gated U-Net and **0.778** for thresholding. Mean IoU was 0.935, 0.897 and 0.653 respectively. The gate did not improve the baseline.

![Experiment comparison](comparison.png)

## Explore the results

Use Python 3.13 in a fresh virtual environment. Run these commands in the repository root. The dashboard starts from the included scores and needs no training run.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Design

```mermaid
flowchart LR
  Phantoms --> Masks --> Training --> Probabilities --> Disagreement
```

The two-level [U-Net](https://arxiv.org/abs/1505.04597) uses binary cross-entropy plus soft Dice loss. The gated variant modulates its high-resolution skip using decoder features. The viewer compares probability maps, absolute disagreement and per-case scores.

## Data and reproduction

The generator creates 128 training and 32 test ellipses with variable contrast, shading and Gaussian noise. For an external research dataset, supply data/train/images, data/train/masks, data/test/images and data/test/masks with matching PNG filenames. Use white foreground on black. Split by subject before importing. Run python experiment.py --folder data.

```bash
python -m unittest -v
python experiment.py
```

The experiment replaces scores.csv and comparison.png. The default run trains for six epochs on CPU. Set --epochs to adjust the budget. New checkpoints are written to runs/. The dashboard always uses the reference weights in weights/ for interactive inference. Results can vary slightly across machines.

## Interpretation

Synthetic shapes contain no anatomy. No patient data or clinical labels were used. These scores cannot predict clinical performance. The 64 × 64 resize can erase fine structures. Model disagreement is uncalibrated. For educational use only.

## Run with Docker

```bash
docker build -t medvision-segmentation .
docker run --rm -p 127.0.0.1:8501:8501 medvision-segmentation
```

Open [the local dashboard](http://localhost:8501). The included workflow runs unit tests on pushes and pull requests.

## Browser inference

The demo runs both networks on the device using ONNX Runtime Web 1.22.0. See [runtime license](docs/ONNX-LICENSE) and [third-party notices](docs/ONNX-ThirdPartyNotices.txt). To regenerate the model files and example inputs from the included weights, install onnx==1.18.0 and run python export_web.py.
