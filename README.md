# Simple YOLO Model 
This repository include the yolo algorithm with all the scripts to perfom object detection

## Tools used
- numpy 
- torch
- matplotlib
- cv2

```bash
# Example
git clone ...
cd project
pip install -r requirements.txt

'''

## Project Structure

YOLO_V1/
│
├── data/
|   ├── utils
|        ├──transforms.py
|   ├── dataset.py
├── model/
│   ├── model.py
├── scripts/
│   ├── anchors.py
│   ├── eval.py
│   ├── loss.py
│   ├── test.py
│   ├── train.py
│
├── requirements.txt
└── README.md