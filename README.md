# GARD-Net

Four-class classification of single-tooth intraoral radiographs (Healthy, Caries, Crowned, Root Canal) using an EfficientNet-B0 backbone and a geometry-aware regional graph.

## 1. Overview

The pipeline stages:

1. **Data loading:** reads one folder per class.
2. **Leakage audit:** exact and near-duplicate detection and removal.
3. **Splitting:** stratified 70:15:15, followed by a cross-split similarity filter.
4. **Training:** weighted cross-entropy with a flip-consistency loss; resumable checkpoints.
5. **Calibration:** temperature scaling fitted on the validation set.
6. **Evaluation:** test metrics with test-time augmentation (TTA).
7. **Visualization:** confusion matrix, ROC, t-SNE, training curves and node attention maps.

## 2. Dataset

**DentIRO: A High-Quality Multi-Class Single-Tooth Intraoral Radiograph Dataset for Automated Dental Diagnosis**
https://doi.org/10.6084/m9.figshare.32086377

The images come from two clinics: Dhaka Dental Care and Ma Dental Care.

| Class | Images |
|---|---|
| Healthy | 1,486 |
| Caries | 604 |
| Crowned | 779 |
| Root Canal | 2,431 |
| **Total** | **5,300** |

Arrange the data with exactly four class folders directly inside `DATA_DIR`. Class names and their order are taken from the folder names.

## 3. Leakage Audit and Splitting

| Step | Rule |
|---|---|
| Exact duplicates | MD5 file hash |
| Near duplicates | Correlation of 64 x 64 grayscale thumbnails >= 0.985, including horizontal mirrors |
| Label conflicts | Removed if identical files, or correlation >= 0.995, carry different labels |
| Deduplication | One image kept per duplicate group |
| Splitting | Stratified 70:15:15 (seed 42) |
| Final filter | Validation and test images with correlation >= 0.97 to training images are removed, as are test images that match validation images |


## 4. Method

```
Radiograph (384 x 384)
 └── EfficientNet-B0
      ├── global average feature ─────────────────────┐
      └── last two stages -> 12 x 12 regional nodes    │
           -> 2 graph blocks (geometry-adaptive edges, │
              top-12 neighbours, 4 heads, local-global │
              gating)                                  │
           -> gated attention pooling ──> gated fusion ┘
                                            ↓
                                   classifier (4 classes)
```

Graph edges combine feature affinity, a learned bias from the relative position, distance and angle of two regions, and a distance decay.

| Setting | Value |
|---|---|
| Loss | Cross-entropy (square-root inverse-frequency weights, label smoothing 0.05) + 0.1 x flip-consistency loss |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 1e-4, cosine annealing |
| Batch size / epochs | 8 / 25 |
| Augmentation | Horizontal and vertical flips, rotation (±15°), brightness and contrast jitter |
| Model selection | Best validation macro F1 (with TTA) |
| TTA | Original, horizontal flip, vertical flip |

## 5. Requirements

- Python 3.9 or later
- A CUDA GPU is recommended (developed on Kaggle)

```bash
pip install torch torchvision timm numpy pandas matplotlib pillow scikit-learn tqdm jupyter
```

## 6. How to Run

1. Upload `GARD-Net.ipynb` to Kaggle.
2. Add the dataset as an input.
3. Turn on a GPU and internet access (needed for the pretrained weights).
4. Set the paths in the `CFG` class:

```python
DATA_DIR   = "/kaggle/input/datasets/sabbir4724/dentiro-segmenation"
OUTPUT_DIR = "/kaggle/working/Sabbir"
RESUME_DIR = None
```

5. Run the notebook.

**Resuming:** a checkpoint (`last.pt`) is saved after every epoch, and running again in the same session continues from it. To resume in a new session, add the previous output as an input and set `RESUME_DIR` to the folder that contains `proposed/`.

For a local run, change `DATA_DIR`, `OUTPUT_DIR` and the hard-coded zip path at the end of the notebook.

## 7. Outputs

Saved in `/kaggle/working/Sabbir/proposed/`, and zipped to `/kaggle/working/Sabbir_proposed.zip`:

| File | Content |
|---|---|
| `best.pt`, `last.pt` | Best weights and resume checkpoint |
| `leakage_audit_table.csv` | Duplicate audit summary |
| `split_train.csv`, `split_val.csv`, `split_test.csv` | Data splits |
| `history.csv` | Training history |
| `test_metrics.json` | Accuracy, balanced accuracy, macro F1, MCC, macro AUC, ECE, temperature |
| `classification_report.txt`, `test_predictions.csv` | Per-class report and predictions |
| `confusion_matrix.png`, `roc_curve.png`, `tsne.png` | Test-set figures |
| `accuracy_curve.png`, `loss_curve.png` | Training curves |
| `node_attention.png` | Attention maps, one test image per class |


## 8. Loading the Trained Model

This script needs `best.pt`, `test_predictions.csv` and `test_metrics.json` from a finished run.

```python
import json

import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

RUN_DIR = "/kaggle/working/Sabbir/proposed"
IMAGE_PATH = "path/to/radiograph.png"  # change this

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CFG:
    IMG_SIZE = 384
    NUM_CLASSES = 4
    BACKBONE = "efficientnet_b0"
    EMBED_DIM = 512
    GRAPH_DIM = 256
    HEADS = 4
    GRAPH_LAYERS = 2
    TOPK = 12
    DROPOUT = 0.3


class GeometryAdaptiveEdges(nn.Module):
    def __init__(self, dim, heads, grid):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(0, 1, grid), torch.linspace(0, 1, grid), indexing="ij")
        pos = torch.stack([xs.flatten(), ys.flatten()], 1)
        rel = pos[None, :, :] - pos[:, None, :]
        dist = rel.norm(dim=-1)
        ang = torch.atan2(rel[..., 1], rel[..., 0])
        self.register_buffer("pos", pos)
        self.register_buffer("dist", dist)
        self.register_buffer("geo", torch.stack([rel[..., 0], rel[..., 1], dist, ang.sin(), ang.cos()], -1))
        self.heads = heads
        self.mlp = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, heads))
        self.q, self.k = nn.Linear(dim, 64), nn.Linear(dim, 64)
        self.decay = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        B, N, _ = x.shape
        aff = self.q(x) @ self.k(x).transpose(1, 2) / 8.0
        prior = -F.softplus(self.decay) * self.dist
        geo_bias = self.mlp(self.geo).permute(2, 0, 1)
        bias = aff.unsqueeze(1).expand(-1, self.heads, -1, -1) + geo_bias.unsqueeze(0) + prior
        score = aff + prior + geo_bias.mean(0)
        eye = torch.eye(N, device=x.device, dtype=torch.bool)
        score = score.float().masked_fill(eye, 1e4)
        idx = score.topk(CFG.TOPK, dim=-1).indices
        mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, idx, True)
        return bias, mask


class GraphBlock(nn.Module):
    def __init__(self, dim, heads, grid):
        super().__init__()
        self.h, self.grid = heads, grid
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.edges = GeometryAdaptiveEdges(dim, heads, grid)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.local = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.gate = nn.Linear(dim * 2, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(CFG.DROPOUT), nn.Linear(dim * 2, dim))
        self.drop = nn.Dropout(CFG.DROPOUT)

    def forward(self, x):
        B, N, C = x.shape
        z = self.n1(x)
        bias, mask = self.edges(z)
        q, k, v = self.qkv(z).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)).float() / (C // self.h) ** 0.5 + bias.float()
        att = att.masked_fill(~mask[:, None], torch.finfo(att.dtype).min).softmax(-1)
        glob = self.proj((self.drop(att) @ v.float()).transpose(1, 2).reshape(B, N, C))
        loc = self.local(z.transpose(1, 2).reshape(B, C, self.grid, self.grid)).flatten(2).transpose(1, 2)
        a = torch.sigmoid(self.gate(torch.cat([loc, glob], -1)))
        x = x + self.drop(a * loc + (1 - a) * glob)
        return x + self.drop(self.ffn(self.n2(x)))


class GARDNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid = CFG.IMG_SIZE // 32
        self.backbone = timm.create_model(CFG.BACKBONE, pretrained=False, features_only=True, out_indices=(3, 4))
        c_mid, ch = self.backbone.feature_info.channels()
        d, e = CFG.GRAPH_DIM, CFG.EMBED_DIM
        self.node_proj = nn.Sequential(nn.Conv2d(ch, d, 1), nn.BatchNorm2d(d), nn.GELU())
        self.mid_proj = nn.Sequential(nn.Conv2d(c_mid, d, 1), nn.BatchNorm2d(d), nn.GELU())
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([GraphBlock(d, CFG.HEADS, self.grid) for _ in range(CFG.GRAPH_LAYERS)])
        self.att_v, self.att_u, self.att_w = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
        self.cnn_proj = nn.Sequential(nn.Linear(ch, e), nn.LayerNorm(e), nn.GELU())
        self.graph_proj = nn.Sequential(nn.Linear(d, e), nn.LayerNorm(e), nn.GELU())
        self.fuse_gate = nn.Linear(e * 2, e)
        self.head = nn.Sequential(nn.Dropout(CFG.DROPOUT), nn.Linear(e, CFG.NUM_CLASSES))

    def forward(self, x):
        f_mid, f = self.backbone(x)
        cnn = self.cnn_proj(f.mean((2, 3)))
        nmap = self.node_proj(f) + F.adaptive_avg_pool2d(self.mid_proj(f_mid), self.grid)
        nodes = nmap.flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            nodes = blk(nodes)
        score = self.att_w(torch.tanh(self.att_v(nodes)) * torch.sigmoid(self.att_u(nodes)))
        node_att = score.float().softmax(1).squeeze(-1)
        graph = self.graph_proj((nodes * node_att.unsqueeze(-1)).sum(1))
        a = torch.sigmoid(self.fuse_gate(torch.cat([cnn, graph], 1)))
        return self.head(a * cnn + (1 - a) * graph), node_att


transform = transforms.Compose([
    transforms.Resize((CFG.IMG_SIZE, CFG.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# class order and temperature saved by the training run
columns = pd.read_csv(f"{RUN_DIR}/test_predictions.csv", nrows=0).columns
classes = [c[len("prob_"):] for c in columns if c.startswith("prob_")]
with open(f"{RUN_DIR}/test_metrics.json") as f:
    T = json.load(f)["temperature"]

model = GARDNet()
model.load_state_dict(torch.load(f"{RUN_DIR}/best.pt", map_location="cpu"))
model.to(device).eval()

x = transform(Image.open(IMAGE_PATH).convert("RGB")).unsqueeze(0).to(device)
with torch.no_grad():
    views = [x, x.flip(3), x.flip(2)]  # test-time augmentation
    mean_probs = sum(model(v)[0].softmax(1) for v in views) / len(views)
    probs = (mean_probs.clamp_min(1e-8).log() / T).softmax(1)[0]

print("Prediction:", classes[probs.argmax().item()])
for name, p in zip(classes, probs.tolist()):
    print(f"  {name}: {p:.4f}")
```


## 9. Contact

**Sabbir Hossain Durjoy**<br>
Health Informatics Research Lab (HIRL)<br>
Department of CSE<br>
Daffodil International University, Bangladesh<br>
Email: [hossain15-4724@diu.edu.bd](mailto:hossain15-4724@diu.edu.bd)

**Sabit Ahamed Preanto**<br>
Health Informatics Research Lab (HIRL)<br>
Department of CSE<br>
Daffodil International University, Bangladesh<br>
Email: [preanto15-5059@diu.edu.bd](mailto:preanto15-5059@diu.edu.bd)
