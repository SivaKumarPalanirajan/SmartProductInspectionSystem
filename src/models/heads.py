import torch
import torch.nn as nn

class SegmentationHead(nn.Module):
    def __init__(self,num_of_classes_segmentation): 
        super().__init__()
        self.final_conv=nn.Conv2d(64,num_of_classes_segmentation,kernel_size=1)

    def forward(self,x):
        return self.final_conv(x)

class ClassificationHead(nn.Module):
    def __init__(self,num_of_classes_classification):
        super().__init__()
        self.avgpool1=nn.AdaptiveAvgPool2d((1,1))
        self.linear1=nn.Linear(256,num_of_classes_classification)

    def forward(self,x):
        x = self.avgpool1(x)
        x = torch.flatten(x,1)
        logits = self.linear1(x) 
        return logits