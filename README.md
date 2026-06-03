# SeeMore VLM

SeeMore VLM is a small PyTorch vision-language model for image question answering experiments. It combines:

- A compact Vision Transformer image encoder.
- A projection head that maps visual tokens into the language model hidden space.
- GPT-2 as the causal language model backbone.
- HuggingFace `datasets` parquet loading for instruction-style multimodal data.

The current training script targets VLM fine-tuning, not plain image classification.

## Project Structure

```text
configs/
  default_config.yaml      Training, data, model, and checkpoint settings
dataloaders/
  dataset.py               HuggingFace parquet dataset and VLM collate function
  transforms.py            Image preprocessing
models/
  vit.py                   Compact ViT encoder
  transformer.py           Transformer encoder blocks
  vlm.py                   ViT + GPT-2 VLM wrapper
utils/
  engine.py                Train/eval loop and checkpointing
  helpers.py               Reproducibility helpers
train.py                   Main training entrypoint
eval.py                    Batch evaluation with a judge model
runme.py                   Interactive image QA script
```

## Setup

Python 3.11 or 3.12 is recommended.

```bash
pip install -r requirements.txt
```

For CUDA training, install the PyTorch build that matches your GPU driver first, then install the remaining requirements.

## Train

Training uses `configs/default_config.yaml` by default:

```bash
python train.py
```

Use a custom config:

```bash
python train.py --config configs/default_config.yaml
```

The training script will download the configured parquet shard into `data/` if it is missing. Checkpoints are saved into `weights/`:

- `seemore_vlm_best.pth`: best validation-loss checkpoint.
- `seemore_vlm_last.pth`: latest epoch checkpoint.

## Inference

After training, run the interactive QA script:

```bash
python runme.py
```

It loads `weights/seemore_vlm_best.pth` by default.

## Evaluation

```bash
python eval.py
```

`eval.py` generates answers for samples and asks a Qwen judge model to compare predictions with ground truth answers.

## Notable Implementation Details

- The collate function masks prompt tokens, so the language loss is applied only to the assistant answer.
- The train loop derives the number of visual tokens from tensor shapes instead of hard-coding `196`.
- ViT sinusoidal positional embeddings are fixed, matching the compact ViT design.
- Checkpoints store model state, optimizer state, epoch, train loss, and validation loss.
