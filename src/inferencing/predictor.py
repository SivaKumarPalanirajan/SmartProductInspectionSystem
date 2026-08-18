import torch 
from src.models.architecture import SmartDefectInspectionModel 
from src.dataset.DatasetCreation import ItemNameMapping,ItemNameMappingReverse
from src.utils.common import * 
from src.constants import PARAMS_PATH
import numpy as np 
from pathlib import Path 

class Predictor:
    def __init__(self):
        self.inf_params=LoadYaml(PARAMS_PATH).inference
        self.device = self.inf_params['device']
        model_state_dict_path = os.path.join(self.inf_params['checkpointing_dir'],self.inf_params['best_model_name'])
        self.model = SmartDefectInspectionModel(num_of_classes_classification=len(ItemNameMapping),num_of_classes_segmentation=1).to(self.device)
        logger.info('Initialized model architecture')
        state_dict = torch.load(model_state_dict_path,map_location=self.device)
        self.model.load_state_dict(state_dict)
        logger.info('Loaded model weights')

    def inference(self,images_path:list)->list[dict]:
        results = []
        for cnt,path in enumerate(images_path,start=1):
            logger.info(f'Performing Inferencing for image {cnt}')
            try:
                img = cv2.imread(path,cv2.IMREAD_COLOR_RGB)

                h,w = img.shape[:2]

                transformed_img = resize_and_normalize(img,'InpImage')

                transformed_img = torch.tensor(transformed_img,dtype=torch.float32).to(self.device).permute(2,0,1).unsqueeze(0)

                self.model.eval()

                with torch.inference_mode():
                    logits_segmentation, logits_classification = self.model(transformed_img)

                probs_segmentation = torch.sigmoid(logits_segmentation)
                mask = (probs_segmentation>0.5).float()
                if mask.sum().item() > 0:
                    is_defective = True 
                else:
                    is_defective = False 

                num_of_defective_pixels = mask.sum().item()
                total_num_of_pixels = mask.numel()

                percentage_of_defective_pixels = (num_of_defective_pixels/total_num_of_pixels)*100

                probs_classification = torch.softmax(logits_classification,dim=1)
                idx = probs_classification.argmax(dim=1).item()
                cls = ItemNameMappingReverse.get(idx)
                confidence_score_classification = probs_classification[0,idx].item()

                overlay = img.copy()

                mask = (
                                    mask
                                    .cpu()
                                    .squeeze(0)    
                                    .squeeze(0)
                                    .numpy()
                                )
                
                resized_mask = cv2.resize(mask,(h,w),interpolation=cv2.INTER_NEAREST)

                overlay[resized_mask == 1] = [255,0,0]

                alpha = 0.5 

                blended = (
                    alpha * img +
                    (1 - alpha) * overlay
                ).astype(np.uint8)
                
                results.append({'mask':resized_mask,
                        'img_with_overlay':blended,
                        'item_name':cls,
                        'confidence_score_classification':confidence_score_classification,
                        'is_defective':is_defective,
                        'num_of_defective_pixels':num_of_defective_pixels,
                        'percentage_of_defective_pixels':percentage_of_defective_pixels})
            except Exception as e:
                logger.exception(f'Inferencing failed for image {cnt} - {e}')
        return results 

    
