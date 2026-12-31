# Object detection for autonomous driving: YOLOv8 vs Faster R-CNN

Compares a fast one-stage detector (YOLOv8-Small) with a slower two-stage detector (Faster R-CNN, ResNet-50) on BDD100K driving images. Both find 10 kinds of road object, from cars and pedestrians to traffic lights.

Built by Samuel Nignamon Gyimah.

## Results

| | Faster R-CNN | YOLOv8-Small |
|---|---|---|
| mAP@50 | **0.498** | 0.348 |
| mAP@50–95 | **0.256** | 0.190 |
| Small / medium / large objects (mAP@50–95) | **0.108 / 0.298 / 0.465** | 0.042 / 0.228 / 0.446 |
| Day / night (mAP@50–95) | **0.266 / 0.233** | 0.195 / 0.178 |
| Time per image | 52 ms | **13 ms** |

Average precision at 0.50 IoU for each class:

| Class | Faster R-CNN | YOLOv8-Small |
|---|---|---|
| Car | **0.788** | 0.651 |
| Traffic sign | **0.658** | 0.415 |
| Traffic light | **0.629** | 0.345 |
| Pedestrian | **0.609** | 0.432 |
| Truck | **0.568** | 0.466 |
| Bus | **0.536** | 0.422 |
| Bicycle | **0.421** | 0.258 |
| Rider | **0.393** | 0.271 |
| Motorcycle | **0.373** | 0.224 |
| Train | 0.000 | 0.000 |

Faster R-CNN is more accurate, and YOLOv8 is about 4× faster.

**How these were measured:** both models were scored with `pycocotools` on all 10,000 validation images. Time is the median to process one image, start to finish, on an RTX 5070 Ti laptop GPU. The scripts in this repo use different scoring methods for each model, so their results differ slightly.

## Limitations

- **Different image sizes:** YOLOv8 trained and ran at 512 px wide, and Faster R-CNN ran at about 1,333 px. This favours Faster R-CNN on small objects. Running the same YOLOv8 weights at 1,280 px doubled its small-object score to 0.094 but cut its large-object score to 0.249, so a fair test means retraining at the larger size.
- **Short training:** 3 epochs on 30,000 of the 70,000 training images.
- **Rare classes:** only 15 trains appear in the validation set, and neither model learned to find them.
- **Notebook charts:** the object-size chart uses placeholder numbers, and the confusion matrix has mislabelled classes. Use the tables above instead.

## Try the demo

**[Open the live demo](https://av-detect-bdd1000k.streamlit.app/)**. If the app is asleep, click the wake button and give it a minute.

To run it on your own computer:

```bash
git clone https://github.com/nigtroy/object_detection_bdd_for_av.git
cd object_detection_bdd_for_av
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/streamlit_app.py
```

The first time you use each model, the app downloads it from [Hugging Face](https://huggingface.co/nigtroy/av-detection-model). You can pick a sample image or upload your own.

## Where things are

| Path | What it is |
|---|---|
| `streamlit_app/` | Demo app and sample images |
| `scripts/train_unified.py` | Trains Faster R-CNN and resumes from checkpoints |
| `scripts/prepare_yolo_data.py` | Converts BDD100K labels to YOLO format |
| `scripts/yolo_train.py` | Trains YOLOv8 |
| `scripts/evaluate_rcnn.py`, `scripts/evaluate_yolo.py` | Original evaluation scripts |
| `object_detection_wit_bdd.ipynb` | Data exploration and side-by-side comparisons |

To retrain, download [BDD100K](https://bdd-data.berkeley.edu/) and change the folder paths at the top of each script. You also need a YOLO dataset file, `bdd.yaml`, listing the image folders and the 10 classes. The dataset has its own licence, so check its terms before reusing the images.
