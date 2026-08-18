def DICE(predicted_mask,gt_mask,smooth=1e-6):
    if predicted_mask.sum()==0 and gt_mask.sum()==0: # Incase there is no segmentation in both gt and predicted (no defects)
        return 1
    intersection=(predicted_mask*gt_mask).sum()
    return (2*intersection+smooth)/(predicted_mask.sum()+gt_mask.sum()+smooth) # add smooth factor to avoid division by zero