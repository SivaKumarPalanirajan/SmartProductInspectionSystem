import yaml 
from pathlib import Path
from box import ConfigBox
import os 
import logging 
from logging import StreamHandler, FileHandler
from datetime import datetime 
import sys 
import cv2 

def SetupLogger():
    dir = 'logs'
    filename = f'{datetime.now().strftime('%d-%m-%Y-%H-%M-%S')}.log'
    complete_dir = os.path.join(dir,filename)

    os.makedirs(dir,exist_ok=True)

    logging.basicConfig(level=logging.INFO, 
                        format='[%(asctime)s] - %(name)s - %(levelname)s - %(module)s - %(lineno)d - %(message)s',
                        handlers=[StreamHandler(sys.stdout),FileHandler(complete_dir)])
    logger = logging.getLogger('SmartDefectInspectionSystem'
                               )
    return logger

logger= SetupLogger()

def LoadYaml(file_path: Path) -> ConfigBox|None: 
    try:
        if os.path.exists(file_path):
            with open(file_path,'r') as f:
                data = yaml.safe_load(f)
                logger.info(f'{file_path} has been loaded')
                return ConfigBox(data)
        else:
            logger.error(f"{file_path} doesn't exist")
            return None
        
    except Exception as e:
        logger.exception(f'Could not open {file_path} due to {e}')

def resize_and_normalize(img, type_of_img, resize_shape = (256,256)):
    if type_of_img == 'mask':
        resized_img = cv2.resize(img, resize_shape,interpolation=cv2.INTER_NEAREST)
    else:
        resized_img = cv2.resize(img, resize_shape, interpolation=cv2.INTER_LANCZOS4)
    normalized_img = resized_img/255.0 
    return normalized_img
