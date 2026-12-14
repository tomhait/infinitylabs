# Off-road perception

A U-Net with a ResNet-18 encoder labels each pixel as one of seven classes. `predict(image)` resizes the image to 512×320, takes the class with the highest score, and expands the mask back to the original size.

Python 3.14.2. The measured run was an Apple M1 Pro. The grader is a Linux CPU. One training run is about an hour on the M1.

## Setup

```bash
pip install -r requirements.txt
```

Inference uses only the files in this folder. It does not download weights and it does not read the dataset.

```python
from PIL import Image
import numpy as np
from predict import predict

image = np.array(Image.open("path/to/development_image.jpg").convert("RGB"))
mask = predict(image)  # (H, W) uint8, class ids 0..6
```

The network is loaded once, at import. Repeated calls on the same image match, and one call does not change the next.

## Weights

`weights/model.pt` is epoch 8. Training began from torchvision ResNet-18, ImageNet-1K V1:

https://download.pytorch.org/models/resnet18-f37072fd.pth

That file is the general ImageNet checkpoint. It was not trained on RELLIS-3D. The decoder was trained from scratch on the `train` rows of `data_manifest.csv`. The epoch was the one with the highest validation mean IoU at 512×320, and `predict` uses that same resolution.

## Data

Download these four archives and extract them into one folder. Use the ID masks, not the color masks. Do not download LiDAR.

| Archive | Use |
|---|---|
| Rellis_3D_pylon_camera_node.zip | RGB frames |
| Rellis_3D_pylon_camera_node_label_id.zip | ID masks |
| Rellis_3D_image_split.zip | train.lst, val.lst, test.lst |
| Rellis_3D_ontology.zip | original class names |

The folder should look like this:

```
Rellis-3D/
  00000/ ... 00004/
    pylon_camera_node/
    pylon_camera_node_label_id/
  train.lst
  val.lst
  test.lst
```

The lists here have 3,302 training pairs and 983 validation pairs. `test.lst` is not used by these scripts.

## Manifest

`data_manifest.csv` has the columns `image_path,mask_path,role`. Paths are relative to the dataset folder above.

| Role | Frames | What it was for |
|---|---|---|
| train | 2,854 | fitting the network |
| selection | 983 | choosing the epoch; every official validation frame |
| evaluation | 1,395 | the same 983 validation frames, plus a 412-frame holdout |

Validation is listed twice, once for each role. The holdout is a later slice of the training list, kept for classes that validation barely contains: dirt, standing water, vehicle, object, asphalt, building, and fence. Thirty-six further training frames sit within about one second of a holdout frame. They were not used to fit the model and not used to score it, so they are absent from the manifest.

Rebuild the file with:

```bash
python make_manifest.py --images /path/to/Rellis-3D --lists /path/to/Rellis-3D
```

`--lists` is the folder that contains `train.lst` and `val.lst`. It can be the same folder as `--images`.

## Training

The shipped checkpoint is the one to run. To repeat the training procedure:

```bash
python train.py --images /path/to/Rellis-3D --manifest data_manifest.csv
```

This downloads the ImageNet file above once, then trains on CPU. The loss is cross-entropy on all seven classes, plus Dice on solid obstacles and people. The encoder learning rate is 1e-4 and the decoder learning rate is 1e-3, with AdamW, weight decay 1e-4, batch 8, and a cosine schedule. Seed 0. The input during training is 512×320. A new file is written to `weights/retrained.pt` and does not replace `weights/model.pt`.

## Report

`report.pdf` covers the data, the model, the comparison, the evaluation, the limitations, and the driving path.
