# Experimental protocol

Study design date: 21 November 2026. Workloads are fixed before the main runs.

After the six-condition CPU and three-condition GPU runs, a separate scale extension was
specified: 100,000 training vectors, 128 dimensions, 512 clusters, five random-start seeds,
the same fixed data seed and the same optimizer budgets. The motivation is to measure
throughput beyond small-matrix overhead on a 6 GB GPU. Its results are kept separate and
must not be called part of the original prespecified matrix or evidence of a typical speedup.

## General benchmark

| Condition | Training rows | Dimensions | k | Purpose |
|---|---:|---:|---:|---|
| Balanced Gaussians | 20,000 | 32 | 32 | Simple recovery and optimization |
| Overlapping anisotropic mixture | 20,000 | 32 | 16 | Unequal geometry and overlapping classes |
| Isolated rare group | 20,000 | 8 | 8 | Count-based revival stress test |
| Low-dimensional overlap | 10,000 | 2 | 8 | Current low-dimensional defaults |
| Tiny workload | 240 | 4 | 6 | Fixed overhead and k-means advantages |
| Embedding-like mixture | 30,000 | 64 | 64 | Larger assignment workload |
| CIFAR-10 ResNet-18 | 5,000 | 512 | 10 | Actual pretrained image representations |
| Long-tailed CIFAR-10 embeddings | ~1,236 | 512 | 10 | 100:1 class prior |
| Same long-tailed training, balanced test | ~1,236 | 512 | 10 | Tail coverage under a changed evaluation prior |

Synthetic data use fixed seed 20261121 and independent train, validation and test draws.
The rare class has 0.6% of the rows, below the default revival share 0.1/k = 1.25%.
This is an intentionally adversarial setting, not a sample of typical embedding data.
The oracle initialization places each centroid at its generating mean and is reported
separately from random-row and k-means++ initialization.

Image extraction samples 500 training, 200 validation and 200 test images per class.
Training uses the official CIFAR training split. Validation and test are disjoint subsets
of the official test split. Their indices are stored with embeddings. The frozen encoder
was pretrained on ImageNet; this experiment does not retrain it or assume no possible
cross-dataset semantic overlap. Official weight preprocessing is used without augmentation.
All image embeddings have unit L2 norm. Clustering uses Euclidean distance with unconstrained
centroids; it is not spherical k-means.

## Optimizers and budgets

CPU: official FAISS `NumpyEmeans` and `faiss.Kmeans`, version 1.16.0.
e-means budgets: 1, 2, 3, 5 epochs. Lloyd budgets: 1, 2, 5, 10, 25 iterations.
e-means without revival is an ablation at five epochs. At d <= 2, also run explicit
count revival at five epochs to distinguish current defaults from the older recipe.
No implementation is modified in site-packages.

CPU main runs use ten optimization seeds and four threads. CUDA runs use five paired
seeds on a selected subset of workloads; the device and scope are in each config.json.
GPU uses official native-float32 e-means and a local full-batch Lloyd reference sharing
the same official assignment primitive. Kernel choice, precision and baseline differences
must accompany any published GPU result.
Native and Triton backends are run separately on Windows. The optional Triton wheel
bundles its compiler tools in the environment. Each GPU workload/budget is warmed before
measured fits. Warmup cost is recorded in general benchmark rows and must be charged for
a cold-start deployment claim.

Every configuration is a fresh complete fit: the e-means batch/step recipe depends on
its requested total budget. Lines connecting budget points are not a single training
trajectory. They must not be described as continuously monitored convergence.

## Evaluation and inference

Primary quality: mean squared distance of independent test vectors to their nearest final
centroid. Distances are recomputed from float64 residuals after common exact FAISS labeling.
ARI, AMI, NMI and silhouette describe different properties and do not replace the objective.
Macro F1 and recall use a majority-class map fitted on training assignments only.

Primary comparison: five e-means epochs versus 25 Lloyd iterations from the same starts.
Also report five passes versus five passes. A 1% relative loss tolerance is fixed in advance.
For each paired seed, form e-means/Lloyd loss ratios and Lloyd/e-means training-time ratios.
Bootstrap medians with 10,000 deterministic resamples. Report pointwise 95% intervals.
These describe optimization variability on fixed data. They are not corrected multiple
comparisons, population inference, or proof of a universal algorithmic advantage.

For the validation-target grid, target Lloyd-25 validation MSE plus 1%. Among independently
trained e-means budgets that meet it, report the fastest observed fit and its test result.
Record target failures. This excludes tuning/search cost and may favor a noisy fast timing;
interpret it as a grid estimate, not deployment latency or exact time to target.

Training wall time excludes shared initialization, evaluation and data preparation. Raw
records additionally charge initialization to both methods. CUDA transfer times and allocation
peaks are recorded separately. Process CPU seconds and training assignment counts are work
proxies. No energy-efficiency claim is supported. CPU memory is sampled every 5 ms within a
shared process; allocator reuse and missed short peaks prevent isolated memory comparisons.

Counterexamples are retained, including k-means quality wins and runtime wins. Report the
whole matrix. New parameter searches or adaptively designed cases must be labeled exploratory
and confirmed with new seeds before making strong claims.

## Curation experiment

Run balanced and 100:1 long-tailed training sets, both against balanced test data. Retain
10% and 25% of training examples. k equals the retained-data budget. Cluster representatives
are selected without labels; classifiers see the labels of the selected examples.
Compare e-means-5, Lloyd-25, uniform random subsets and the full training set.

Logistic regression uses C in {0.1, 1, 10}; validation accuracy selects C and smaller C
breaks ties. Test data never select a subset or model. Use five paired selection seeds.
Report per-class retention, test accuracy, balanced accuracy, macro F1, rare-class recall,
classifier convergence and selection plus classifier time. Cached embedding extraction
is a common, separately recorded one-time cost.
