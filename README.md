# Parking Space Detection

A computer vision application that detects individual parking spaces in a photograph of a parking lot and classifies each as free or occupied. It runs as a Streamlit web app where you upload an image and receive an annotated result with counts.

Live demo: https://parkingspacedetector.streamlit.app

## Description

You upload a photo of a parking lot. The app runs a fine-tuned YOLOv8 model over it, draws a box around every parking space it finds, labels each as free or occupied, and reports three numbers: total spaces, free spaces and occupied spaces. The confidence threshold is adjustable from the sidebar and the annotated image can be downloaded.

The problem is occupancy counting. A lot operator needs to know how full a lot is without sending someone to walk it, and a driver wants to know whether a space is likely to be available. One photo answers both.

## How It Works

The model is YOLOv8n fine-tuned on an annotated parking lot dataset with two classes, `free_parking_space` and `not_free_parking_space`, defined in `data.yaml`.

At inference the image is resized so its longest side is at most 640 pixels, which keeps prediction time predictable regardless of upload size. Predicted box coordinates are scaled back to the original resolution before drawing, so the annotation matches the input dimensions. Boxes whose class falls outside the two known classes are discarded. Free spaces are drawn green and occupied spaces red, with counts accumulated as boxes are processed.

## Results

The application classifies each detected space and reports aggregate occupancy. Accuracy depends on camera angle and lot density. Overhead or elevated views give the most reliable results because spaces are less occluded. Low-angle handheld photos, where cars overlap their neighbours, produce more missed and duplicated detections.

## Tech Stack

- Ultralytics YOLOv8 for detection
- PyTorch as the underlying framework
- OpenCV for resizing and drawing
- Streamlit for the interface
- NumPy and Pillow for array and image handling

## Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Open http://localhost:8501. Trained weights are expected at `models/best.pt`.

## Training Your Own Model

Arrange your dataset in YOLO format so images and labels sit under `dataset/train/images`, `dataset/train/labels`, `dataset/val/images` and `dataset/val/labels`. `convert_dataset.py` is included for datasets that ship in another annotation format.

Then train:

```bash
python train.py
```

The script fine-tunes from `yolov8n.pt` for 50 epochs at 640 pixels with early stopping after 10 epochs without improvement, and copies the best weights to `models/best.pt` on completion.

The default configuration targets CPU so it runs on a laptop without a discrete GPU. On a GPU, change `device="cpu"` to `device=0` in `train.py` and raise the batch size. Batch size is left at the Ultralytics default of 16.

## Project Structure

```
parking_space_detector/
├── app.py                 Streamlit application
├── train.py               YOLOv8 fine-tuning script
├── convert_dataset.py     Dataset format converter
├── data.yaml              Dataset configuration and class names
├── models/
│   └── best.pt            Trained weights
├── profile.jpg            Author photo used in the app footer
├── requirements.txt
├── LICENSE
└── README.md
```

## Configuration

The confidence threshold is a sidebar slider. Lowering it favours recall, since a missed occupied space is usually worse than an occasional false box. Raising it reduces false positives but starts dropping genuine detections in crowded lots.

`data.yaml` sets the class mapping. If you retrain on a dataset with a different number of classes, update `nc` and the `names` mapping there and confirm the class indices still match the order used in `app.py`.

## Limitations

The model is trained for one viewpoint style. A model tuned on overhead lots underperforms on street-level angled shots. Very large lots with hundreds of spaces can also exceed the model's ability to resolve small boxes at 640 pixels; tiling the image into overlapping crops and merging the results is the standard fix.

## Author

Noman Khan
GitHub: https://github.com/nomankhan0347893-web

## License

Apache License 2.0. See [LICENSE](LICENSE).
