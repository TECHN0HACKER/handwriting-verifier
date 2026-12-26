# Handwriting Writer Verification Using Deep Learning

An open-set handwriting verification system built with PyTorch. A shared-weight Siamese CNN compares two handwritten word images and estimates whether they were written by the same person, including writers never seen during training. Unlike closed-set writer classification, it does not require the writer to belong to a predefined set of identities.

**Final tuned model:** 87.43% test accuracy at the EER threshold · 0.9412 ROC-AUC · 12.57% EER · 1,053,153 trainable parameters.

The held-out evaluation used 10,000 single-word comparison pairs from 99 unseen writers.

## Key features

- Lightweight four-block Siamese CNN with 512-dimensional L2-normalized style embeddings in the tuned configuration.
- Symmetric, learned comparison head using element-wise absolute differences and products of embeddings.
- Writer-disjoint training, validation and test splits to assess generalization to unseen writers.
- Lexical hard-negative sampling to reduce reliance on word identity.
- Validation-only Platt scaling for probability calibration.
- Single-word and experimental multi-word inference through a command-line interface.

## Dataset

**Source:** [IAM Handwriting Word Database (Kaggle)](https://www.kaggle.com/datasets/nibinv23/iam-handwriting-word-database).

The reported experiment used 96,611 filtered word images across 656 writers.

| Split | Writers | Word images |
| --- | ---: | ---: |
| Training | 459 | 70,406 |
| Validation | 98 | 13,346 |
| Test | 99 | 12,859 |
| **Total** | **656** | **96,611** |

The split is deterministic (seed 42), approximately 70/15/15 by writer, and stratified by whether writers have one or multiple forms. No writer appears in more than one split.

The indexer reads form and word metadata from XML embedded in a readable PNG within each form (`xml` or `Description`), rather than relying on the flat text annotation file. It excludes unknown or missing writer IDs, missing or empty images, invalid component boxes, punctuation-only transcriptions, excessive image widths and duplicate bounding boxes.

Preprocessing converts images to grayscale, suppresses the background using the XML line threshold when available (fallback: 175; cutoff: min(230, threshold + 45)), inverts pixel values so ink is bright, and proportionally downsizes oversized words onto a zero-padded 64 × 256 canvas. Images are never stretched or enlarged.

Training and validation pair sampling alternates positive (same writer) and negative (different writer) labels. Positive pairs prioritize different forms or lines. For 35% of negative sampling attempts, the sampler tries to match transcriptions across different writers, falling back to a random negative when no match is available. Thus, 35% is the hard-negative attempt probability, not a guaranteed realized fraction.

## Model architecture

The two input images are processed independently by the same encoder.

```text
Word A                             Word B
   |                                  |
   +------ Shared 4-block CNN --------+
   |                                  |
Mean + max pooling               Mean + max pooling
   |                                  |
Projection + L2 norm             Projection + L2 norm
   |                                  |
512-D embedding a                512-D embedding b
   |                                  |
   +--------- concat(|a-b|, a*b) ------+
                       |
               1024-D pair features
                       |
               MLP: 1024 -> 256 -> 64 -> 1
                       |
                    Raw logit
                       |
               Platt calibration
                       |
              Same-writer probability
```

The encoder uses four convolutional blocks with 32, 64, 128 and 192 channels, each containing a 3 × 3 convolution, batch normalization, ReLU and 2 × 2 max pooling. Adaptive mean and max pooling reduce each feature map to a combined 384-dimensional vector, followed by a projection MLP of 384 → 512 → D and L2 normalization.

The comparison head concatenates absolute differences and element-wise products, making the comparison order-invariant in evaluation mode. It uses an MLP of 2D → 256 → 64 → 1 with ReLU and dropout (0.15) between linear layers. Its output is a raw logit, trained using `BCEWithLogitsLoss` without a preceding sigmoid.

### Tensor dimensions

| Stage | Default baseline (D = 256) | Tuned model (D = 512) |
| --- | --- | --- |
| Input batch | `[B, 1, 64, 256]` | `[B, 1, 64, 256]` |
| Final convolutional feature map | `[B, 192, 4, 16]` | `[B, 192, 4, 16]` |
| Concatenated pooled features | `[B, 384]` | `[B, 384]` |
| L2-normalized embedding | `[B, 256]` | `[B, 512]` |
| Pair features | `[B, 512]` | `[B, 1024]` |
| Raw comparison logits | `[B]` | `[B]` |
| Calibrated probabilities | `[B]` | `[B]` |
| Trainable parameters | 790,753 | 1,053,153 |

Here, B is the batch size. The source code defaults to 256-dimensional embeddings for baseline compatibility; the optimized model is selected with `--embedding-dim 512` during training.

## Experimental results

Six configurations were compared using validation data with the same writer split, seed and 15-epoch training budget. The best-performing configuration used 512-dimensional embeddings, a learning rate of 0.0005 and a batch size of 64.

| Metric | Baseline | Tuned model |
| --- | ---: | ---: |
| Validation accuracy at EER threshold | 80.68% | **88.49%** |
| Validation ROC-AUC | 0.8844 | **0.9514** |
| Validation EER | 19.32% | **11.51%** |
| Test accuracy at EER threshold | 80.41% | **87.43%** |
| Test ROC-AUC | 0.8824 | **0.9412** |
| Test EER | 19.59% | **12.57%** |

The tuned checkpoint achieved its best validation loss (0.2529) at epoch 12. On the held-out test benchmark, it improved accuracy by 7.02 percentage points and reduced EER by 7.02 percentage points relative to the baseline.

Test confusion matrix at the test-derived EER logit threshold (0.2658):

| Actual / Predicted | Different writer | Same writer |
| --- | ---: | ---: |
| Different writer | 4,372 | 628 |
| Same writer | 629 | 4,371 |

The reported accuracy uses a threshold derived from the test ROC curve; it is not accuracy at a fixed deployment threshold or a calibrated probability cutoff of 0.5.

Platt scaling was fitted on 10,000 validation-pair logits, yielding a validation Brier score of 0.0811 and log-loss of 0.2717. These are in-sample calibration diagnostics, not independent test calibration measurements.

## Installation

Use Python 3.10 or newer.

```bash
python -m pip install torch pillow numpy scikit-learn matplotlib
```

The code selects CUDA when available and otherwise runs on CPU. Torchvision is not required.

Download and extract the dataset separately. Set `--image-root` to the directory containing the category directories (`a01`, `a02`, etc.), for example:

```text
<dataset>/iam_words/words/a01/a01-000u/*.png
```

The dataset, generated metadata index and trained model weights are not included in the supplied project files. The following steps generate the required artifacts.

## Reproduce the tuned model

Run these commands from the project directory.

```bash
# 1. Build the writer-disjoint metadata index.
python build_index.py --image-root "C:/path/to/dataset/iam_words/words" --output metadata_index.csv --min-text-length 1 --seed 42

# 2. Verify the forward pass (the built-in smoke test uses the 256-D baseline).
python model.py

# 3. Train the optimized 512-D model.
python train.py --index metadata_index.csv --output-dir runs/handwriting --epochs 15 --train-pairs 30000 --val-pairs 6000 --batch-size 64 --lr 0.0005 --embedding-dim 512 --seed 42

# 4. Score validation pairs and fit calibration exclusively on validation data.
python evaluate.py --index metadata_index.csv --checkpoint runs/handwriting/best.pt --split val --pairs 10000 --seed 2026 --output val_scores.csv
python calibrate.py --validation-scores val_scores.csv --output runs/handwriting/calibration.json --plot runs/handwriting/validation_reliability.png

# 5. Evaluate the held-out test split after model-selection choices are frozen.
python evaluate.py --index metadata_index.csv --checkpoint runs/handwriting/best.pt --split test --pairs 10000 --seed 2026 --output test_scores.csv
```

The training script uses AdamW (weight decay 0.0001), BCE with logits, gradient clipping at 5.0, and ReduceLROnPlateau (factor 0.5, patience 2). The checkpoint with the lowest validation loss is saved as `best.pt`; training also saves `last.pt`, `settings.json` and `history.json`.

To reproduce the original baseline, use `--embedding-dim 256 --batch-size 32 --lr 0.001` and a separate output directory. For a quick pipeline check, use a smaller number of pairs and epochs. Exact scores may vary with dataset versions, filters, dependencies and hardware.

## Inference

Compare two individual word images:

```bash
python predict.py --checkpoint runs/handwriting/best.pt --calibration runs/handwriting/calibration.json --reference reference.png --questioned questioned.png
```

Alternatively, pass directories of pre-cropped word PNGs or multiple image paths to either argument:

```bash
python predict.py --checkpoint runs/handwriting/best.pt --calibration runs/handwriting/calibration.json --reference reference_words/ --questioned questioned_words/
```

The script returns a JSON object containing the raw comparison logit, estimated same-writer probability, image counts and calibration status. It loads the embedding dimension from the checkpoint. Multi-word inference averages the embeddings on each side, re-normalizes the resulting prototypes and compares them using the learned head.

If the calibration file is missing, the script falls back to an uncalibrated sigmoid and explicitly labels the result as such. Always use calibration fitted for the exact checkpoint being evaluated.

To run the synthetic smoke demo or repeat real-image inference:

```bash
python demo.py
python demo.py --checkpoint runs/handwriting/best.pt --calibration runs/handwriting/calibration.json --reference reference_words/ --questioned questioned_words/
```

## Project structure

| File | Purpose |
| --- | --- |
| `build_index.py` | Parse metadata, filter images and construct writer-disjoint splits |
| `dataset.py` | Image preprocessing and writer-aware pair sampling |
| `model.py` | Shared CNN encoder and symmetric comparison head |
| `train.py` | Train the model and save checkpoints |
| `evaluate.py` | Generate evaluation pairs, ROC-AUC, EER and confusion matrices |
| `calibrate.py` | Fit Platt scaling and generate a validation reliability diagram |
| `predict.py` | Single-word and multi-word verification |
| `demo.py` | Synthetic smoke test and real-image demo |

## Limitations and future work

- This is an experimental handwriting verification system, not a validated forensic identification tool. Its output should not be treated as proof of authorship.
- Estimated probabilities depend on the approximately balanced validation-pair prevalence and the data distribution used for calibration; they are not universal posterior probabilities.
- The benchmark uses sampled IAM word pairs, not a realistic forensic collection with intentional disguise, forgery, different pens or varying capture conditions. The evaluation sampler also attempts same-word matching on some negative pairs; it differs from the training sampler.
- Single short words contain limited stylistic information. Multi-word prototype averaging is implemented but was not independently benchmarked or trained end-to-end.
- The implementation has no training augmentation and uses a fixed fallback preprocessing threshold for images without XML line metadata.
- Future evaluation should include cross-form and same-word subsets, independent calibration checks, confidence intervals, fixed validation-selected decision thresholds and cross-domain testing.
