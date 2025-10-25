import torch
import torch.optim as optim
import tldm
from torch.utils.data import DataLoader
import sys
import os

from model import YOLO
from loss import yolo_loss
from data.dataset import YOLODataset
from data.utils.tranforms import train_tranforms

# global variables
GRID_SIZE = 7
NUM_CLASSES = 20
NUM_ANCHORS = 3

LEARNING_RATE = 0.001

NUM_EPOCHS = 20
BATCH_SIZE = 8

def main()
    #--------------------------#

    model_name = sys.argv[1]

    train_dataset = YOLODataset(img_dir = "data/train/images", label_dir = "data/train/labels", tranforms = train_tranforms)
    train_loader = DataLoader(dataset= train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = YOLO(grid_size = GRID_SIZE, num_classes = NUM_CLASSES, num_anchors = NUM_ANCHORS)
    optimizer = optim.Adam(model.parameters, lr = LEARNING_RATE)
    criterion = yolo_loss

    for epoch in tldm(range(NUM_EPOCHS)):
        
        model.train() # set model to train mode
        epoch_loss = 0

        for images, targets in train_loader:
            images = images.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            targets = targets.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

            # forward pass
            predictions = model(images)

            # calculate loss
            loss = criterion(predictions, targets, num_classes = NUM_CLASSES)

            # backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # calc total loss
            epoch_loss = loss.item()

            print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {epoch_loss:.4f}")


    torch.save(model.state_dict(), os.path.join("saved_models/",f"{model_name}.pth"))



if __name__ == "__main__":
    main()