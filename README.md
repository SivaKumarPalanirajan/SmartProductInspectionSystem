# Smart Product Inspection System 

## Overview 
The system utilizes a **Multi-task U-Net for Joint Segmentation and Classification**. 
Given an image, the system can simultaneously predict:
1) **Class of the product** -  `Bottle`, `Grid`, `Metal Nut`, `Screw`, `Zipper`, `Cable`, `Wood` 
2) **Presence of defect** and the **defect segmentation mask**

Inference results, along with additional metadata, are stored in **MongoDB**.

These details are designed such that they can be consumed downstream by the Agent for resolving queries regarding the manufacturing process (eg. Per-product quality metrics).

### Detection Page
![Detection Page part 1](assets/DetectionPage1.png)
![Detection Page part 2](assets/DetectionPage2.png)

### Agent Chat Interface 
![Agent UI](assets/AgentPage.png)

## Architecture 
### Architecture of the model
![Architecture of the model](assets/Architecture.png)

- **Loss functions** : Binary Cross Entropy Loss (Binary Segmentation) and Cross Entropy Loss (Multiclass Classification)  
- **Metrics used** : DICE and Accuracy

### Application Flow
![Application flow](assets/ApplicationFlow.png)

**Tools available to the agent**:
- DuckDuckGoSearchRun
- QueryProductDatabase
- GetCurrentDate

## Tech Stack 

|**Component**|**Technology**|
|----|----|
|Model Training| Pytorch, Accelerate, OpenCV and Pillow|
|Agent|Langgraph and Langchain|
|LLM serving and inference | vLLM|
|DB|MongoDB|
|Experiment Tracking| MLflow|
|UI|Streamlit|
|Checkpointer/Memory|MySQL|

## Setup and Usage
### Prerequisites
&emsp;→ MongoDB is installed and running. <br>
&emsp;→ The MONGODB_URL parameter is present in the .env file.  <br>
&emsp;→ An LLM with native tool-calling support is hosted and accessible.vLLM was utilized during development. <br>
&emsp;→ The MODEL_ENDPOINT parameter is present in the .env file.  <br>
&emsp;→ The MODEL_NAME parameter is present in the .env file.  <br>

### Installation
#### 1. Clone the repo 
```bash 
git clone https://github.com/SivaKumarPalanirajan/SmartProductInspectionSystem.git
cd SmartProductInspectionSystem
``` 

#### 2. Install requirements 
```bash
pip install -r requirements.txt
```

### Training
#### 1. JSON creation for training
Once you have the data ready, you can move the defective samples from `test` to `train` and then run:
```bash 
python -m src.dataset.DatasetTransformation
```
Since MVTec AD was originally designed for unsupervised training, this 
script restructures it for supervised training by generating per-image 
JSON files with fields such as `FilePath`, `IsDefective`, 
`MaskPath`, `ItemName`, and `DefectName`.

#### 2. Begin training with multiple GPUs
```bash 
accelerate launch -m src.pipelines.TrainingPipeline
```

### Application usage 
#### 1. Run streamlit app 
```bash 
streamlit run app.py
``` 

By using the streamlit app, you can do inference with the trained model.

The inferencing results will be stored in MongoDB.

#### 2. Chat with an Assistant 
If an LLM has been successfully hosted and configured, the assistant can be used within the Streamlit application. 

The agent will be available in this page where the user can ask queries regarding the products that are recorded in the database.

## Results

| **Metric** | **Value** |
|----|----|
|DICE| 0.9012 |
|Segmentation Accuracy| 0.9966|
|Classification Accuracy| 1.0000 |

## Dataset
This project uses the **MVTec Anomaly Detection (MVTec AD)** dataset, 
originally introduced by MVTec Software GmbH.

- **Original source:** https://www.mvtec.com/company/research/datasets/mvtec-ad
- **Obtained via:** Kaggle mirror (https://www.kaggle.com/datasets/ipythonx/mvtec-ad)
- **License:** CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/) 


**Subset used:** <br>
This project uses 7 of the 15 MVTec AD categories:
`Bottle`, `Grid`, `Metal Nut`, `Screw`, `Zipper`, `Cable` and `Wood`.

**Modifications:** <br>
This project uses a **supervised** setup (rather than the original unsupervised 
setup), the structure was adapted as follows:

- All defect related samples were moved from `test` into 
  `train`. Each category's `train/` folder now contains both normal and defective 
  samples together.
- For each category, a set of per-sample JSON metadata files was generated 
  (one JSON per image) with the following keys:
    ["FilePath","IsDefective","MaskPath","ItemName","DefectName"]

  These JSONs act as a per-image index/label file used directly by the 
  data loader,

**Citation**<br>
If you use this project, please also cite the original MVTec AD papers:

>Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger,
> "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
>IEEE Conference on Computer Vision and Pattern Recognition,
> 9584-9592, 2019. DOI: 10.1109/CVPR.2019.00982

## Acknowledgments
- MVTec Software GmbH for the original MVTec AD dataset.
- ResNet encoder initialized from ImageNet-pretrained weights (torchvision, 
  BSD-3-Clause license).
