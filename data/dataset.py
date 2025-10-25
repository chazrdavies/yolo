import torch
from torch.utils.data import Dataset
import cv2
import os



class YOLODataset(Dataset):

    def __init__(self, img_dir, label_dir, tranforms = None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transforms = tranforms
        self.images = os.listdir(img_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # get image and label path
        img_path = os.path.join(self.img_dir, self.images[index])
        label_path = os.path.join(self.label_path, self.images[index].replace(".jpg", ".txt"))

        # load images
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        #load annotations
        boxes = []
        with open(label_path, "r") as f:
            for line in f.readlines():
                class_label, x, y, w, h = map(float, line.strip().split())
                boxes.append([class_label, x, y, w, h])

        if self.tranforms:
            image = self.tranforms(image)

        return image, torch.tensor(boxes)
    
    



    

