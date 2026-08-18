import os 
import json 

JSON_DIR='Data/DataJson'

def get_json(item_name):
    """
    Convert the dataset into a structure which can be used for training 
    """

    gt_path=os.path.join('Data',item_name,'ground_truth')
    inp_path=os.path.join('Data',item_name,'train')
    os.makedirs(os.path.join(JSON_DIR,item_name),exist_ok=True)
    for folder in os.listdir(inp_path):
        if folder=='good':
            good_samples_path=os.path.join(inp_path,folder)
            for file_name in os.listdir(good_samples_path):
                item_info={"FilePath":os.path.join(good_samples_path,file_name), 
                                        "IsDefective": 0, 
                                        "MaskPath": None, 
                                        "ItemName":item_name, 
                                        "DefectName": 'N/A'}
    
                with open(os.path.join(JSON_DIR,item_name,f'{file_name.split('.')[0]}-{folder}.json'),'w') as f:
                    json.dump(item_info,f,indent=4)
                    
        else:
            defect_samples_path=os.path.join(inp_path,folder)
            defect_gt_path=os.path.join(gt_path,folder)
            for file_name in os.listdir(defect_samples_path):
                item_info={"FilePath":os.path.join(defect_samples_path,file_name), 
                            "IsDefective":1, 
                            "MaskPath": os.path.join(defect_gt_path,f"{file_name.split('.')[0]}_mask.png") if os.path.exists(os.path.join(defect_gt_path,f"{file_name.split('.')[0]}_mask.png")) else 'Not Found', 
                            "ItemName":item_name, 
                            "DefectName": folder}
                
                with open(os.path.join(JSON_DIR,item_name,f'{file_name.split('.')[0]}-{folder}.json'),'w') as f:
                    json.dump(item_info,f,indent=4)

if __name__ == '__main__':
    get_json('Bottle')
    get_json('Grid')
    get_json('Metal_nut')
    get_json('Screw')
    get_json('Zipper')
    get_json('Cable')
    get_json('Wood')