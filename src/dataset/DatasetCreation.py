import numpy as np 
from torch.utils.data import Dataset
import cv2 
import json 
import os 
import torch 
from src.utils.common import resize_and_normalize

ItemNameMapping = {'Bottle':0,'Grid':1,'Metal_nut':2,'Screw':3,'Zipper':4,'Cable':5,'Wood':6,'Good':7,}
ItemNameMappingReverse={k:j for j,k in ItemNameMapping.items()}

class dataset(Dataset):
    def __init__(self,item_json_dir):
        self.json_data_paths=[os.path.join(item_json_dir,filename) for filename in os.listdir(item_json_dir)]
        

    def __len__(self):
        return len(self.json_data_paths)
    
    def __getitem__(self, index):
        with open(self.json_data_paths[index],'r') as f:
            json_data=json.load(f)

        inp_image=cv2.imread(json_data['FilePath'],cv2.IMREAD_COLOR_RGB)
        
        if json_data.get('MaskPath') is not None:
            mask = cv2.imread(json_data['MaskPath'],cv2.IMREAD_GRAYSCALE)

        else:
            mask = np.zeros(inp_image.shape[:2], dtype=np.uint8,)        # For empty mask - needed for good samples

        image=resize_and_normalize(inp_image,'InpImage')
        mask=resize_and_normalize(mask,'mask')
            
        return {
            "image": torch.tensor(image,dtype=torch.float32).permute(2,0,1),
            "mask": torch.tensor(mask,dtype=torch.float32).unsqueeze(0),
            "product": torch.tensor(ItemNameMapping.get(json_data["ItemName"]),dtype=torch.long),
            "defect": json_data["DefectName"],
            "is_defective": json_data["IsDefective"]
        }
