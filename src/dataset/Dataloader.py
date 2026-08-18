from torch.utils.data import DataLoader,ConcatDataset,random_split
from src.dataset.DatasetCreation import dataset 
import torch

class DataLoaderCreation: 
    def __init__(self):
        BottleData=dataset('Data/DataJson/Bottle')
        GridData=dataset('Data/DataJson/Grid')
        Metal_nutData=dataset('Data/DataJson/Metal_nut')
        ScrewData=dataset('Data/DataJson/Screw')
        ZipperData=dataset('Data/DataJson/Zipper')
        CableData=dataset('Data/DataJson/Cable')
        WoodData=dataset('Data/DataJson/Wood')

        self.full_dataset = ConcatDataset([
            BottleData,
            GridData,
            Metal_nutData,
            ScrewData,
            ZipperData,
            CableData,
            WoodData
        ])

    def PerformTrainTestSplit(self,train_ratio=0.8,val_ratio=0.2):

        total_size = len(self.full_dataset)

        train_dataset, val_dataset = random_split(
            self.full_dataset,
            [train_ratio, val_ratio],
            generator=torch.Generator().manual_seed(42)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=16,
            num_workers=8,
            persistent_workers=True,
            pin_memory=True,
            shuffle=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=16,
            num_workers=8,
            persistent_workers=True,
            pin_memory=True,
            shuffle=False
        )

       

        return train_loader,val_loader
