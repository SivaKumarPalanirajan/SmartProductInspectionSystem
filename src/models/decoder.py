import torch 
import torch.nn as nn
import torchvision.models as models 

class DoubleConv(nn.Module):
    def __init__(self,inp_ch,out_ch):
        super().__init__()

        self.convblock=nn.Sequential( 
            nn.Conv2d(inp_ch,out_ch,kernel_size=3,padding=1),
            nn.BatchNorm2d(out_ch), 
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch,out_ch,kernel_size=3,padding=1),
            nn.BatchNorm2d(out_ch), 
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        return self.convblock(x)

class DecoderBlock(nn.Module):
    def __init__(self,inp_ch,skip_ch,out_ch): 
        super().__init__()

        self.up = nn.ConvTranspose2d(inp_ch,out_ch,kernel_size=2,stride=2)
        self.doubleconv=DoubleConv(out_ch+skip_ch,out_ch)

    def forward(self,x,skip):

        x=self.up(x)

        x=torch.cat([x,skip],dim=1) # Skip connection

        x=self.doubleconv(x)

        return x 
    