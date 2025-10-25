import torch
import torch.nn as nn
import numpy

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride = 1, padding = 0):
        super(ConvBlock, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))
    



class YOLOBackbone(nn.Module):

    def __init__(self):
        super(YOLOBackbone, self).__init__()

        self.layers = nn.Sequential(
            ConvBlock(3, 32, kernel_size= 3, stride = 1, padding=1), 
            nn.MaxPool2d(kernel_size=2, stride = 2),
            ConvBlock(32, 64, kernel_size= 3, stride = 1, padding=1), 
            nn.MaxPool2d(kernel_size=2, stride = 2),
            ConvBlock(64, 128, kernel_size= 3, stride = 1, padding=1), 
            nn.MaxPool2d(kernel_size=2, stride = 2)
        )

    def forward(self, x):
        return self.layers(x)
    


class YOLOHead(nn.Module):

    def __init__(self, grid_size, num_classes, num_anchors):
        super(YOLOHead, self).__init__()

        self.grid_size = grid_size
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        self.detector = nn.Conv2d(128, num_anchors * (5 + num_classes), kernel_size=1)

    def forward(self, x):
        return self.detector(x).permute(0,2,3,1).contiguous()
    



class YOLO(nn.Module):

    def __init__(self, grid_size, num_classes, num_anchors):
        super(YOLO, self).__init__()

        self.backbone = YOLOBackbone()
        self.head = YOLOHead(grid_size, num_classes, num_anchors)

    def forward(self, x):
        features = self.backbone(x)
        predictions = self.head(features)
        return predictions
    