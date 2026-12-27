# InkLab model card

## Intended use

Study confidence, disagreement and sensitivity in classification of isolated handwritten digits 0 through 9. The training distribution is the [MNIST database](https://www.tensorflow.org/datasets/catalog/mnist) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. Images originate from NIST handwritten digits. No writer identity or demographic information is used.

The [download mirror](https://github.com/fgnt/mnist) supplies four gzip-compressed IDX files. The loader checks the [pinned SHA-256 digests](../inklab/mnist.sha256) before decompression. The bundled examples include selected test cases and 2,000 training images for visual comparison. Review dataset redistribution terms for the intended deployment.

## Training protocol

- Seed 2026. A seeded permutation splits the official 60,000 training images into 55,000 optimization examples and 5,000 validation examples. The 10,000 official test images remain separate. This is an image-level split.
- Intensities in [0, 1] are normalized with fixed MNIST constants 0.1307 and 0.3081. Training samples get independent random affine transforms with angles up to 0.22 radians, inverse sampling scale 0.88–1.12 and translations up to 1.68 pixels per axis.
- AdamW, cross-entropy, a one-cycle learning rate schedule peaking at 0.002 and batches of 256. The final epoch supplies each checkpoint. The training script sets four CPU threads. Numerical results can vary with hardware and library versions.
- CNN uses 5×5 and 3×3 convolutional layers, max pooling and a 96-dimensional hidden layer for retrieval. MLP uses widths 256 and 96 with GELU. ViT uses 16 non-overlapping 7×7 patches, learned positions, two pre-norm transformer blocks, four heads, 64 channels and mean pooling. They train for 7, 12 and 14 epochs respectively.
- The evaluation script fits one scalar temperature per network by minimizing validation cross-entropy over [0.25, 4]. For a model with logits z and temperature T, the output is softmax(z / T). The ensemble averages three probability vectors with equal weight. No further temperature is fitted to the ensemble.

## Interpretation

**Calibration.** Log loss is mean negative log probability of the true class, with a floor of 1e-12. Expected calibration error (ECE) is the count-weighted absolute gap between top-class confidence and empirical accuracy in 10 equal-width bins. ECE is bin-dependent and can conceal errors within subgroups. Validation fitting slightly worsened the CNN’s test ECE from 0.140% to 0.158%. Calibrating each model does not guarantee a calibrated average.

**Review policy.** Flag any disagreement or ensemble confidence below 90%. The policy is illustrative. Review is a recommendation, and no human decisions were collected. Coverage measures the fraction accepted. Accepted accuracy uses only accepted cases as its denominator. The simulator reuses test outcomes at cutoffs from 50% to 100%. Selecting a deployment cutoff would require separate validation with representative inputs, error costs and review capacity.

**Sensitivity.** Occlusion masks a 5×5 window at 196 positions, clipping at image boundaries. The displayed value is the positive drop in the original top-class logit divided by the maximum drop for that model and image. Colors cannot be compared quantitatively between models. A hidden patch can introduce an unnatural input. These maps measure perturbation effects and do not reveal a causal reasoning process.

**Embedding search.** The gallery contains the first 2,000 rows of the seeded training partition. Cosine similarity compares L2-normalized CNN hidden activations. Gallery labels never enter the prediction. Similarity is relative to this small gallery and is not a probability.

**Robustness.** Rotation uses bilinear sampling and zero padding about the image center. Rotations are applied to the same 10,000 test examples. Results across angles are paired observations. Browser sketches go through an extra resizing and centering step. MNIST accuracy cannot estimate accuracy for visitors’ drawings.

## Artifacts

- `models.safetensors` contains all three state dictionaries. Startup verifies its SHA-256 against `report.json`.
- `examples.npz` stores unsigned image bytes, labels, sample IDs and reference embeddings. The failure explorer deliberately oversamples errors. Its sample mix cannot be used to estimate accuracy.
- `report.json` contains training settings, temperatures, parameter counts, reliability bins, confusion matrices, rotation measurements and policy sweeps. See [evaluation code](../inklab/evaluate.py).
