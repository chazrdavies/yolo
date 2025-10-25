import torch
import torch.optim as optim
import tldm
from torch.utils.data import DataLoader
import sys
import os

from data.dataset import YOLODataset
from model import YOLO
from data.utils.tranforms import train_tranforms
from loss import yolo_loss

# global variables
GRID_SIZE = 7
NUM_CLASSES = 20
NUM_ANCHORS = 3
BATCH_SIZE = 8
PATH = os.path.join("saved_models/",f"{sys.argv[1]}.pth")

model = torch.load(PATH, weights_only=False)
model.eval()

test_dataset = YOLODataset(img_dir = "data/test/images", label_dir = "data/test/labels", tranforms = train_tranforms)
test_loader = DataLoader(dataset= test_dataset, batch_size=BATCH_SIZE, shuffle=True)

model = YOLO(grid_size = GRID_SIZE, num_classes = NUM_CLASSES, num_anchors = NUM_ANCHORS)

criterion = yolo_loss

