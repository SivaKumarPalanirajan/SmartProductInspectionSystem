import torch 
import torch.nn as nn 
import torch.optim as optim 
import os
from src.dataset.DatasetCreation import ItemNameMapping
from src.dataset.Dataloader import DataLoaderCreation
from src.metrics.dice import DICE
from src.models.architecture import SmartDefectInspectionModel
from tqdm import tqdm
from src.utils.common import LoadYaml,logger
from src.constants import PARAMS_PATH
import mlflow 
from accelerate import Accelerator 
from accelerate.utils import broadcast

class Trainer:
    def __init__(self):
            
        dataloader=DataLoaderCreation()

        self.TRAINING_PARAMS = LoadYaml(PARAMS_PATH).train 

        self.train_loader,self.val_loader = dataloader.PerformTrainTestSplit()
        self.MODEL_DIR = self.TRAINING_PARAMS['checkpointing_dir']
        self.best_model_name = self.TRAINING_PARAMS['best_model_name']
        self.last_epoch_checkpoint_name = self.TRAINING_PARAMS['final_epoch_checkpoint_name']
        
        self.accelerator = Accelerator()

        if self.accelerator.is_main_process:
            mlflow.set_experiment('ModelTraining')



    def train(self):

        os.makedirs(self.MODEL_DIR,exist_ok=True) 

        model = SmartDefectInspectionModel(num_of_classes_classification=len(ItemNameMapping),num_of_classes_segmentation=1)

        logger.info('Initialized model')

        criterion_segmentation = nn.BCEWithLogitsLoss()
        criterion_classification = nn.CrossEntropyLoss()

        optimizer = optim.AdamW(
            model.parameters(),
            lr= float(self.TRAINING_PARAMS['lr']),
            weight_decay= float(self.TRAINING_PARAMS['weight_decay'])
        )

        model_acc,train_loader_acc,val_loader_acc,optimizer_acc = self.accelerator.prepare(model,self.train_loader,self.val_loader,optimizer)

        device = self.accelerator.device 

        logger.info('Initialized optimizer')

        num_epochs = int(self.TRAINING_PARAMS['epochs'])

        current_patience = 0 
        patience_limit = int(self.TRAINING_PARAMS['early_stopping_patience_limit'])
        best_dice = torch.tensor(0.0,device=device) 
        best_val_loss = torch.tensor(float('inf'),device=device) 

        if self.accelerator.is_main_process:
            mlflow.start_run(run_name='Model Train')
            mlflow.log_params({
                "num_of_epochs": int(self.TRAINING_PARAMS['epochs']),
                "lr" : float(self.TRAINING_PARAMS['lr']),
                "weight_decay" : float(self.TRAINING_PARAMS['weight_decay'])
            })

        for epoch in range(1,num_epochs+1):

            model_acc.train()


            train_loss = torch.tensor(0.0,device=device)
            train_correct_pixels= torch.tensor(0,device=device)
            train_correct_classifiction= torch.tensor(0,device=device)
            train_total_pixels= torch.tensor(0,device=device)
            train_total_samples= torch.tensor(0,device=device)
            should_stop_training = torch.tensor(0,device=device)
            
            with torch.enable_grad():
                for batch in tqdm(train_loader_acc,desc=f'Train [{epoch}/{num_epochs}]',leave=False, disable= not self.accelerator.is_main_process):

                    images=batch['image']
                    masks=batch['mask']
                    items=batch['product']

                    images = images.to(device)
                    masks = masks.to(device)
                    items = items.to(device)

                    logits_segmentation,logits_classification = model_acc(images)

                    # calc for segmentation
                    probs_segmentation=torch.sigmoid(logits_segmentation)
                    pred_masks=(probs_segmentation>0.5).float()
                    train_correct_pixels+=(pred_masks==masks).sum()
                    train_total_pixels+=masks.numel()

                    # calc for classification
                    preds_classif = logits_classification.argmax(dim=1)
                    train_correct_classifiction+=(preds_classif==items).sum()

                    # Loss calc
                    segmentation_loss = criterion_segmentation(logits_segmentation, masks)
                    classification_loss = criterion_classification(logits_classification,items)

                    combined_loss = segmentation_loss + classification_loss # Add both losses together 

                    optimizer_acc.zero_grad()

                    self.accelerator.backward(combined_loss)

                    optimizer_acc.step()

                    train_loss += combined_loss.detach()*images.size(0)

                    train_total_samples+=images.size(0)

            train_total_samples = self.accelerator.reduce(train_total_samples,reduction='sum')
            train_loss = self.accelerator.reduce(train_loss,reduction='sum')
            train_correct_pixels = self.accelerator.reduce(train_correct_pixels,reduction='sum')
            train_total_pixels = self.accelerator.reduce(train_total_pixels,reduction='sum')
            train_correct_classifiction = self.accelerator.reduce(train_correct_classifiction,reduction='sum')

            train_loss /= train_total_samples

            train_accuracy_segmentation=train_correct_pixels/train_total_pixels
            train_accuracy_classification=train_correct_classifiction/train_total_samples

            if self.accelerator.is_main_process:
                mlflow.log_metric('Training Accuracy Classification',train_accuracy_classification,step=epoch)
                mlflow.log_metric('Training Loss - combined',train_loss,step=epoch)

            model_acc.eval()

            val_loss = torch.tensor(0.0,device=device)
            val_correct_pixels= torch.tensor(0,device=device)
            val_correct_classifiction= torch.tensor(0,device=device)
            dice_sum_value= torch.tensor(0.0,device=device)
            val_total_pixels= torch.tensor(0,device=device)
            val_total_samples= torch.tensor(0,device=device)
            
            with torch.no_grad():
                for batch in tqdm(val_loader_acc,desc=f'Val [{epoch}/{num_epochs}]',leave=False,disable= not self.accelerator.is_main_process):

                    images=batch['image']
                    masks=batch['mask']
                    items=batch['product']

                    images = images.to(device)
                    masks = masks.to(device)
                    items = items.to(device)

                    logits_segmentation,logits_classification = model_acc(images)
                
                    # calc for segmentation
                    probs_segmentation=torch.sigmoid(logits_segmentation)
                    pred_masks=(probs_segmentation>0.5).float()
                    val_correct_pixels+=(pred_masks==masks).sum().item() # Correct Pixels
                    val_total_pixels+=masks.numel() # Get the total number of pixels in all the images of each batch 

                    # calc for classification
                    preds_classif = logits_classification.argmax(dim=1)
                    val_correct_classifiction+=(preds_classif==items).sum()

                    # Loss calc
                    segmentation_loss = criterion_segmentation(logits_segmentation, masks)
                    classification_loss = criterion_classification(logits_classification,items)

                    combined_loss = segmentation_loss + classification_loss # Add both losses together 

                    val_loss += combined_loss.item() * images.size(0)

                    for cnt in range(images.size(0)):

                        current_pred = pred_masks[cnt]
                        current_mask = masks[cnt]

                        dice_sum_value+=DICE(current_pred,current_mask)

                    val_total_samples+=images.size(0)

            val_total_samples = self.accelerator.reduce(val_total_samples,reduction='sum')
            val_loss = self.accelerator.reduce(val_loss,reduction='sum')
            val_correct_pixels = self.accelerator.reduce(val_correct_pixels,reduction='sum')
            dice_sum_value = self.accelerator.reduce(dice_sum_value,reduction='sum')
            val_total_pixels = self.accelerator.reduce(val_total_pixels,reduction='sum')
            val_correct_classifiction = self.accelerator.reduce(val_correct_classifiction,reduction='sum')

            val_loss /= val_total_samples
            dice_score = dice_sum_value / val_total_samples
            val_accuracy_segmentation = val_correct_pixels / val_total_pixels
            val_accuracy_classification=val_correct_classifiction/val_total_samples

            if self.accelerator.is_main_process:
                mlflow.log_metric('Validation Accuracy Classification',val_accuracy_classification,step=epoch)
                mlflow.log_metric('Validation Loss - combined',val_loss,step=epoch)
                mlflow.log_metric('DICE Score',dice_score,step=epoch)

                if (dice_score>best_dice) or (val_loss<best_val_loss):  # Use DICE and val loss for early stopping
                    best_dice = dice_score 
                    unwrapped_model = self.accelerator.unwrap_model(model_acc)
                    torch.save(unwrapped_model.state_dict(),os.path.join(self.MODEL_DIR,self.best_model_name))
                    mlflow.pytorch.log_state_dict(unwrapped_model.state_dict(),'BestModelStateDict.pt')
                    current_patience = 0
                    logger.info(f'Best model saved at epoch {epoch}')
                else:
                    if current_patience >= patience_limit:
                        unwrapped_model = self.accelerator.unwrap_model(model_acc)
                        checkpoint = {"epoch": epoch , 'model': unwrapped_model.state_dict() , "optimizer": optimizer.state_dict(), "Combined Val Loss": val_loss}
                        torch.save(checkpoint,os.path.join(self.MODEL_DIR,self.last_epoch_checkpoint_name))
                        logger.info('Training stopped ---- Early Stopping')
                        logger.info('Checkpoint has been saved')
                        should_stop_training.fill_(1)
                    else:
                        current_patience+=1

                
                logger.info(
                    f"Epoch [{epoch}/{num_epochs}] ||"
                    f" Training Accuracy Classification: {train_accuracy_classification:.4f} |"
                    f" Validation Accuracy Classification: {val_accuracy_classification:.4f} |"
                    f" Training Accuracy Segmentation: {train_accuracy_segmentation:.4f} |"
                    f" Validation Accuracy Segmentation: {val_accuracy_segmentation:.4f} |"
                    f" DICE: {dice_score:.4f} |"
                    f" Combined Loss (Train/Val): {train_loss:.4f} / {val_loss:.4f}"
                )

            broadcast(should_stop_training,from_process = 0)
            if should_stop_training.item() == 1:
                break

if __name__ == "__main__":
    obj1 = Trainer()
    obj1.train()