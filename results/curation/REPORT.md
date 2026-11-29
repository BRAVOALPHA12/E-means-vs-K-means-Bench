# Image dataset curation: downstream evidence

Select 10% or 25% of CIFAR-10 training images by clustering cached, frozen ResNet-18 embeddings. Train the same supervised linear classifier on selected images; choose C on validation accuracy; evaluate on an independent balanced test split. Labels never influence the clustering or representative selection.

The long-tailed condition has a fixed 100:1 training class ratio. Its balanced test split measures coverage beyond the head-class training prior. Uniform random subsets and all available training images are controls.

| Dataset | Kept | Method | Accuracy | Balanced accuracy | Rare recall | Selection seconds | Pipeline seconds |
|---|---:|---|---:|---:|---:|---:|---:|
| cifar10_resnet18 | 10% | emeans | 0.786 | 0.786 | n/a | 0.076 | 0.187 |
| cifar10_resnet18 | 10% | lloyd | 0.785 | 0.785 | n/a | 0.072 | 0.185 |
| cifar10_resnet18 | 10% | random | 0.779 | 0.779 | n/a | 0.000 | 0.113 |
| cifar10_resnet18 | 25% | emeans | 0.812 | 0.812 | n/a | 0.142 | 0.340 |
| cifar10_resnet18 | 25% | lloyd | 0.817 | 0.817 | n/a | 0.163 | 0.357 |
| cifar10_resnet18 | 25% | random | 0.811 | 0.811 | n/a | 0.000 | 0.200 |
| cifar10_resnet18 | 100% | full | 0.845 | 0.845 | n/a | 0.000 | 1.324 |
| cifar10_resnet18_longtail_balanced_test | 10% | emeans | 0.393 | 0.392 | 0.000 | 0.053 | 0.109 |
| cifar10_resnet18_longtail_balanced_test | 10% | lloyd | 0.376 | 0.376 | 0.000 | 0.036 | 0.090 |
| cifar10_resnet18_longtail_balanced_test | 10% | random | 0.367 | 0.367 | 0.000 | 0.000 | 0.058 |
| cifar10_resnet18_longtail_balanced_test | 25% | emeans | 0.437 | 0.437 | 0.000 | 0.034 | 0.124 |
| cifar10_resnet18_longtail_balanced_test | 25% | lloyd | 0.422 | 0.422 | 0.000 | 0.024 | 0.112 |
| cifar10_resnet18_longtail_balanced_test | 25% | random | 0.425 | 0.425 | 0.000 | 0.000 | 0.089 |
| cifar10_resnet18_longtail_balanced_test | 100% | full | 0.524 | 0.524 | 0.010 | 0.000 | 0.220 |

These are frozen-feature linear-probe results on a modest sample, not evidence that training a new vision model on a large curated corpus will have the same outcome. Embedding extraction is a common one-time cost excluded from the cached-embedding pipeline timings. See summary.json for paired bootstrap intervals and runs.jsonl for per-class counts, recall and convergence. Small selection timings are noisy. No improvement is assumed in advance.
