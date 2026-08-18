import streamlit as st 
import torch 
from PIL import Image 
import torch.nn as nn 
import cv2 
from src.utils.common import resize_and_normalize
import numpy as np 
from src.models.architecture import SmartDefectInspectionModel
from datetime import datetime 
import pymongo as pym
from dotenv import load_dotenv 
import os 
from src.utils.common import LoadYaml 
from src.constants import PARAMS_PATH

load_dotenv()

st.set_page_config(layout='wide')

ItemNameMapping = {'Bottle':0,'Grid':1,'Metal nut':2,'Screw':3,'Zipper':4,'Cable':5,'Wood':6,'Good':7}

ItemNameMappingReverse={k:j for j,k in ItemNameMapping.items()}

inf_params=LoadYaml(PARAMS_PATH).inference
device = inf_params['device']

@st.cache_resource 
def pull_model_and_collection():
    client = pym.MongoClient(os.environ['MONGODB_URL'])
    db = client['SmartDefectInspection']
    collection = db.manufacturing_line 

    model=SmartDefectInspectionModel(num_of_classes_classification=len(ItemNameMapping),num_of_classes_segmentation=1).to(device)
    model.load_state_dict(torch.load(os.path.join(inf_params["checkpointing_dir"],inf_params['best_model_name']),map_location=device))
    return model,collection

st.title('Defect Detector')
st.info('Upload product images to identify defects')
files=st.file_uploader('Image upload',accept_multiple_files=True)

col1,col2,col3 = st.columns(3)
with col2:
    start_processing = st.button('Start Processing')
if files and start_processing:
    model,collection=pull_model_and_collection()
    model.eval()
    original_images=[]
    normalized_images=[]

    for file in files:
        image = Image.open(file).convert('RGB')
        file_name = file.name
        w,h = image.size

        image_np = np.array(image)
        normalized_img = resize_and_normalize(image_np,'InpImage')
        normalized_img = torch.tensor(normalized_img,dtype=torch.float32).permute(2,0,1).unsqueeze(0)
        normalized_img=normalized_img.to(device)

        with torch.no_grad():
            logits_segmentation,logits_classification = model(normalized_img)

            probs_classification = torch.softmax(logits_classification,dim=1)
            pred_classification = logits_classification.argmax(dim=1)
            cls = ItemNameMappingReverse.get(pred_classification.item())
            confidence_score_classification = probs_classification[0,pred_classification.item()].item()

            probs_segmentation = torch.sigmoid(logits_segmentation)
            pred_mask = (probs_segmentation>0.5).float()

            num_of_defective_pixels = pred_mask.sum().item()
            total_num_of_pixels = pred_mask.numel()

            percentage_of_defective_pixels = (num_of_defective_pixels/total_num_of_pixels) *100

            pred_mask = (
                    pred_mask
                    .cpu()
                    .squeeze(0)    
                    .squeeze(0)
                    .numpy()
                )
            
            resized_mask = cv2.resize(pred_mask,(h,w),interpolation=cv2.INTER_NEAREST)

            overlay = image_np.copy()
            
            overlay[resized_mask == 1] = [255, 0, 0]

            alpha = 0.5

            blended = (
                alpha * image_np +
                (1 - alpha) * overlay
            ).astype(np.uint8)

        st.divider()

        col1,col2=st.columns(2)

        with col1:
            st.title('Original Image')
            st.image(image,width=500)
        with col2:
            st.title('Overlay Image')
            st.image(blended,width=500)

        col3,col4,col5,col6=st.columns(4)
        col3.metric('Item',cls)
        col4.metric('Class Confidence',f"{round(confidence_score_classification*100,2)}%")
        col5.metric('Number of Pixels with defect', int(num_of_defective_pixels))
        col6.metric('Percentage of defective pixels', f"{round(percentage_of_defective_pixels,2)}%")

        collection.insert_one({
            'FileName': file_name,
            'Date': datetime.now().replace(hour=0, minute=0, second=0, microsecond=0),
            'ItemName': cls,
            'NumberOfDefectivePixels': num_of_defective_pixels,
            'PercentageOfDefectivePixels': round(percentage_of_defective_pixels,2),
            'IsDefective': True if int(num_of_defective_pixels)>0 else False
        })