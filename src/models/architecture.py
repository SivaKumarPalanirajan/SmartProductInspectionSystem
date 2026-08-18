import torch.nn as nn 
import torch 
from src.models.decoder import DecoderBlock 
from src.models.encoder import ResnetEncoder 
from src.models.heads import SegmentationHead,ClassificationHead

class SmartDefectInspectionModel(nn.Module):
    def __init__(self,num_of_classes_classification,num_of_classes_segmentation=1): 

        super().__init__()

        self.encoder=ResnetEncoder()

        self.classification_head = ClassificationHead(num_of_classes_classification=num_of_classes_classification)

        self.decoderblock3=DecoderBlock(256,128,128)

        self.decoderblock2=DecoderBlock(128,64,64)

        self.decoderblock1=DecoderBlock(64,64,64)
        self.final_up = nn.ConvTranspose2d(
                64,
                64,
                kernel_size=2,
                stride=2
            )
        
        self.segmentation_head= SegmentationHead(num_of_classes_segmentation=num_of_classes_segmentation)

    def forward(self,x):

        # ResNet Encoder
        x0,x1,x2,x3=self.encoder(x)

        # Classification Path 
        classification_logits = self.classification_head(x3)

        # Segmentation Path
        d3=self.decoderblock3(x3,x2)
        d2=self.decoderblock2(d3,x1)
        d1=self.decoderblock1(d2,x0)
        x=self.final_up(d1)
        segmentation_logits=self.segmentation_head(x)

        return segmentation_logits,classification_logits