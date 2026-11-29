# Third-party software, models and datasets

Licensing of original project code is recorded separately in the root LICENSE file when the owner supplies one. This notice preserves upstream attribution and does not replace any upstream terms.

- **FAISS / e-means**, Meta: MIT. See [FAISS_LICENSE](third_party/FAISS_LICENSE) and [wheel notices](third_party/FAISS_THIRD_PARTY_NOTICES). The measured source snapshots may contain FAISS implementation files for provenance.
- **Flash-KMeans 0.3.1**, upstream authors: Apache-2.0. See [FLASH_KMEANS_LICENSE](third_party/FLASH_KMEANS_LICENSE). The official implementation is installed as a dependency; measured source snapshots retain the code used.
- **DINOv2**, Meta: see the [official repository license](https://github.com/facebookresearch/dinov2/blob/main/LICENSE). The pinned source archive, including its license, is downloaded into the local data cache. Refer to upstream terms for model use.
- **PyTorch/torchvision and other dependencies** retain their own licenses. They are downloaded into project-local environments; the repository bundles do not include installed environments or wheels.

**Dataset and checkpoint terms are separate from the benchmark code.** SOP, Flowers102 and CIFAR-10 images, pretrained checkpoints, and extracted embeddings are not included in the source bundle. Follow the official dataset/model terms and citations when downloading or using them. The bundled experimental row-index protocols are not image datasets or model weights.

- [Stanford Online Products](https://cvgl.stanford.edu/projects/lifted_struct/)
- [Oxford Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [DINOv2](https://github.com/facebookresearch/dinov2)

Some V1 explanatory media contain example CIFAR-10 thumbnails; they remain dataset examples with attribution, rather than being relicensed as original benchmark illustrations. Frozen source archives preserve upstream headers and attribution. No license choice for this repository changes upstream software, dataset or checkpoint rights.
