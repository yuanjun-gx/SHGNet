# SHGNet
# SHGNet

Core implementation of **Two-Level Graph Modeling with Sparse Behavioral Cues and Preceding Behavioral Evidence for Multimodal Depression Screening**.

Authors: Jun Yuan, Meiwei Zhang, Qiushi Cui, and Wenyuan Li.

This repository provides the complete SHGNet classification model and a D-Vlog training example using the released acoustic and facial-landmark features. It contains data loading, standardization, sliding windows, graph construction, model implementation, and training. Dataset files and pretrained checkpoints are not distributed.

## Model

- **CMSBC — Context Modeling of Sparse Behavioral Cues:** adaptive frame-level attention modeling (AFLAM) scores and weights frame features; a distance-weighted frame graph updates features with graph convolutional networks (GCNs); the selected keyframes are averaged into a segment representation.
- **PBEA — Preceding Behavioral Evidence Aggregation:** a directed segment graph restricts incoming messages to preceding segments, with graph attention network v2 (GATv2) layers aggregating their evidence.
- **CEAVF — Context-Enhanced Audiovisual Fusion:** bidirectional cross-attention exchanges information between the two segment sequences, followed by masked averaging, concatenation, and classification.

The audio and video branches share the graph-construction parameters but have separate feature-update parameters. Graphs use hard thresholds in both training and inference; zero-forward surrogate terms supply gradients to the topology parameters during training.

## Files

| File | Purpose |
| --- | --- |
| models/config.py | Dataset paths, windows, dimensions, training and checkpoint settings |
| models/data.py | Original feature loading, validity checks, normalization, windows and batching |
| models/graphs.py | Distance-based graphs, PyG GCN and PyG GATv2 |
| models/model.py | Complete SHGNet model |
| models/run.py | Data audit, training, checkpoint selection and final evaluation |
| datasets/README.md | Required D-Vlog input layout |

## Installation

Use Python 3.11 for the supplied server environment. The CUDA environment follows the existing project's pinned CUDA 12.4 configuration:

~~~bash
conda env create -f environment.yml
conda activate shgnet
~~~

Alternatively, install PyTorch for your machine first, then:

~~~bash
python -m pip install -r requirements.txt
~~~

The code uses PyTorch Geometric's GCNConv and GATv2Conv. No face detector, raw-media extractor or downloaded encoder is needed: the example reads the original D-Vlog feature arrays directly.

## Prepare data

Obtain the D-Vlog features separately and follow [datasets/README.md](datasets/README.md). Set the data path in models/config.py, or pass --data-root. Run commands from this repository root, the directory containing models/:

~~~bash
python -m models.run audit --data-root /path/to/dvlog --report runs/data_audit.json
~~~

The audit reports usable records, invalid steps, trimming and exclusions without modifying any input files. It preserves the existing policy: lengths differing by at most one step are trimmed to their shared length; larger mismatches and records without valid frames in either branch are excluded and recorded.

## Configure and train

All persistent settings are in models/config.py. D-Vlog window and stride are specified once in DATASET_DEFAULTS; model and training settings are in CONFIG. Command-line options override those values for one run:

~~~bash
python -m models.run train --data-root /path/to/dvlog --device cuda:0
~~~

For another GPU use cuda:1, cuda:2, etc.; use cpu for a CPU run. The program validates the requested device. To set each graph layer's output dimension independently:

~~~bash
python -m models.run train --data-root /path/to/dvlog --device cuda:0 --gcn-out-dims 256 128 --gatv2-out-dims 128 64
~~~

Each output list defines both the number of layers and their dimensions. If a list is None, gcn_layers or gatv2_layers controls the number of layers, with width as their default output dimension. Each GATv2 output dimension and the fusion width must be divisible by heads. Dimension-changing projections are created only where needed.

Use frame_pooling="keyframe" and keyframe_ratio to select the fraction of valid frames retained for aggregation. The "mean" setting averages all valid frames and follows the existing implementation's mean mode, which bypasses AFLAM scoring and feature weighting.

The configuration retains the current source defaults; it is not an exported best-trial configuration. Training creates a new parameter-named directory under runs/dvlog/ for each invocation.

### Split and checkpoint behavior

The default configuration follows the existing experiment runner: the official validation subset is merged into training, and checkpoints are selected using the test subset. These test scores are therefore involved in model selection. Feature normalization is fitted on the effective training subset only.

To retain the official validation subset for checkpoint selection and evaluate the selected checkpoint on the test subset:

~~~bash
python -m models.run train --data-root /path/to/dvlog --device cuda:0 --keep-validation --checkpoint-fold valid --evaluate-test
~~~

A checkpoint is eligible when F1, precision and recall are positive, specificity is positive, and the maximum difference among F1/precision/recall does not exceed CONFIG["max_metric_gap"]. This value is on a 0–1 scale; the copied source default is 0.05. Eligible checkpoints are ranked by the mean of F1, precision and recall, then specificity, precision, and lower loss. If no checkpoint is eligible, metrics.json reports no_eligible_checkpoint rather than substituting an ineligible model.

## Outputs

Each training directory contains:

- config.json and audit.json: resolved options and data audit;
- normalization.npz: training-derived feature statistics, not a dataset cache;
- history.json: per-epoch losses, evaluation metrics and graph parameters;
- best_model.pt: selected state dictionary, when an eligible epoch exists;
- metrics.json and predictions.csv: final selected-checkpoint metrics and per-video predictions.

For the default test-selected protocol, the console prints the test metrics each epoch. Validation-selected runs store their per-epoch validation metrics in history.json. Class 0 is normal; class 1 is depression. F1, precision and recall refer to class 1; macro_f1 is also reported.

The public model can be imported as:

~~~python
from models import SHGNet
~~~

Instantiate it with the architecture settings stored in config.json before loading a checkpoint. Parameter names remain compatible with the original complete-model implementation. Abbreviations and internal names retained for checkpoint compatibility do not change the SHGNet computation.
