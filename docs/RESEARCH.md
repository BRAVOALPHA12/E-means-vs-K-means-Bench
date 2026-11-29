# Verified research and implementation notes

Checked on 21 November 2026. All papers below are preprints; their claims are not treated
as independent measurements from this repository.

1. Bessa et al., [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501),
   submitted 6 November 2026. The paper motivates a loss-versus-computation comparison on
   embedding workloads. Its reported speedups depend on data scale, hardware and kernels.
2. Meta FAIR's [official FAISS e-means implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
   and [benchmark reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means).
   This project installs the published FAISS 1.16.0 wheel and hashes its implementation.
   It does not silently copy mutable `main` code over the installed package.
3. Weiss, [Small Is Not Dead: Distance-Aware Cluster Revival for e-means](https://arxiv.org/abs/2611.18238),
   submitted 13 November 2026. Count-only revival motivates testing isolated small groups
   and a no-revival ablation. Disabling revival is a diagnostic, not a universal fix.
4. Assylbekov, [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065),
   submitted 17 November 2026. The constructions concern the printed recipe and low
   intrinsic dimension. They should not be presented as a measured failure rate on
   general image embeddings, or assumed to apply unchanged to updated package defaults.

The installed implementation chooses the quality batch law for d <= 16 and disables revival
by default for d <= 2. It also documents differences between shipped scaling-law coefficients
and the printed paper. The resolved recipe and unused threshold are recorded for every fit.
Online objectives and last-pass labels are not final nearest-centroid evaluations.

The isolated-rare-group test is an independent adaptation of the mechanism documented in
[FAISS issue #5907](https://github.com/facebookresearch/faiss/issues/5907), with a new fixed
data draw and independent held-out samples. It is not claimed as a new failure mechanism.

On Windows, this study separately tests native PyTorch and Triton CUDA backends. The
[Triton Windows project](https://github.com/triton-lang/triton-windows) documents RTX 30-series
support and bundled CUDA/compiler tools. Its PyTorch 2.9-compatible Triton 3.5.1.post24 wheel
was installed locally and both algorithms' GPU warmups passed. The baseline remains a
shared-primitive full-batch Lloyd reference, not Flash-KMeans. `QuantizedEmeans(quantizer=None)`
avoids automatic BF16 casting and keeps the comparison in float32. No changes to the official
implementation are needed.

Supporting primary documentation:

- [PyTorch installation and previous versions](https://pytorch.org/get-started/previous-versions/)
- [Torchvision ResNet-18 and official pretrained weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [CIFAR-10 dataset and original report](https://www.cs.toronto.edu/~kriz/cifar.html)
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- [uv storage locations and overrides](https://docs.astral.sh/uv/reference/storage/)
