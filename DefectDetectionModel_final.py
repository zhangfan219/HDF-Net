import torch
import torch.nn as nn
from torchvision.transforms.functional import rgb_to_grayscale
from AttentionBlock import *
from MEGANet_attn import EGA, make_laplace_pyramid
from tranxnet import HybridTokenMixer
from DSNet import MSA
from MRF3Net import MPE


class DefectDetectionModel_final(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(DefectDetectionModel_final, self).__init__()
        # Encoder with reduced channels
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
                                  nn.MaxPool2d(2))
        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.MaxPool2d(2))
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(), nn.MaxPool2d(2))
        self.enc4 = nn.Sequential(nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.GELU(), nn.MaxPool2d(2))

        # Attention with reduced parameters
        self.ega1 = EGA(64)
        self.ega2 = EGA(128)
        self.mpe2 = MPE(128)
        self.mpe3 = MPE(256)
        self.d_mixer3 = HybridTokenMixer(256)
        self.d_mixer4 = HybridTokenMixer(512)
        self.msa4 = MSA(512, r=8)

        # Decoder with reduced channels
        self.up1 = nn.Sequential(
            nn.PixelShuffle(2),
            nn.Conv2d(512 // 4, 256, 3, padding=1)
        )
        self.dec1 = nn.Sequential(nn.Conv2d(512, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU())
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU())
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU())
        self.up4 = nn.ConvTranspose2d(64, out_channels, 2, stride=2)
        self.final = nn.Sigmoid()

        self.out2 = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        self.out3 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        grayscale_img = rgb_to_grayscale(x)
        edge_feature = make_laplace_pyramid(grayscale_img, 5, 1)
        edge_feature = edge_feature[1]

        e1 = self.enc1(x)  # (64,128,128)
        e2 = self.enc2(e1)  # (128,64,64)
        e3 = self.enc3(e2)  # (256,32,32)
        e4 = self.enc4(e3)  # (512,16,16)

        mpe2 = self.mpe2(e2)
        mpe3 = self.mpe3(e3)     # (256,32,32)
        d_mixer3 = self.d_mixer3(mpe3)  # (256,32,32)
        msa4 = self.msa4(e4)  # (512,16,16)
        d_mixer4 = self.d_mixer4(msa4)

        d1 = self.up1(d_mixer4)  # (256,32,32)
        d1 = torch.cat([d1, d_mixer3], dim=1)
        d1 = self.dec1(d1)  # (256,32,32)

        d2 = self.up2(d1)  # (128,64,64)
        out3 = self.out3(d2)  # (1,64,64)
        ega2 = self.ega2(edge_feature, mpe2, out3)
        d2 = torch.cat([d2, ega2], dim=1)
        d2 = self.dec2(d2)  # (128,64,64)

        d3 = self.up3(d2)  # (64,128,128)
        out2 = self.out2(d3)  # (1,128,128)
        ega1 = self.ega1(edge_feature, e1, out2)  # (128,64,64)
        d3 = torch.cat([d3, ega1], dim=1)
        d3 = self.dec3(d3)  # (64,128,128)

        out = self.up4(d3)     # (1,256,256)
        out = self.final(out)  # (1,256,256)
        return out
