import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(1,16)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(16,32)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(32,64)

        self.up2 = nn.ConvTranspose2d(64,32,2,stride=2)
        self.dec2 = DoubleConv(64,32)

        self.up1 = nn.ConvTranspose2d(32,16,2,stride=2)
        self.dec1 = DoubleConv(32,16)

        self.final = nn.Conv2d(16,1,1)

    def forward(self,x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))

        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = torch.cat([d2,e2],dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1,e1],dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.final(d1))