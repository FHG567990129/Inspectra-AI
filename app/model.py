import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import  resnet18,ResNet18_Weights


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        backbone=resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        self.stem=nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )

        self.layer1=backbone.layer1
        self.layer2=backbone.layer2
        self.layer3=backbone.layer3

        for parameter in self.parameters():
            parameter.requires_grad=False

        self.eval()
    def forward(self,x):

         x=self.stem(x)
         x=self.layer1(x)

         feature2=self.layer2(x)
         feature3=self.layer3(feature2)

         feature2=F.adaptive_avg_pool2d(
            feature2,
            output_size=feature3.shape[-2:]
         )

         feature=r=torch.cat(
            [feature2,feature3],
            dim=1
         )

         return feature

if __name__ == "__main__":

    model = FeatureExtractor()

    sample = torch.randn(1, 3, 224, 224)

    with torch.inference_mode():
        output = model(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Feature channels:", output.shape[1])    