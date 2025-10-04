from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from transformers import AutoModel, AutoImageProcessor

# Abstract Backbone class
class Backbone(nn.Module, ABC):
    def __init__(self):
        super(Backbone, self).__init__()
    
    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def get_dimension(self):
        pass

    @abstractmethod
    def get_out_size(self, in_size):
        pass

    def get_transform(self):
        pass


# Official DINOv2 backbones from torch hub (https://github.com/facebookresearch/dinov2#pretrained-backbones-via-pytorch-hub)
class DinoV2Backbone(Backbone):
    def __init__(self, model_name):
        super(DinoV2Backbone, self).__init__()
        self.model = torch.hub.load('facebookresearch/dinov2', model_name)

    def forward(self, x):
        b, c, h, w = x.shape
        out_h, out_w = self.get_out_size((h, w))
        x = self.model.forward_features(x)['x_norm_patchtokens']
        x = x.view(x.size(0), out_h, out_w, -1).permute(0, 3, 1, 2) # "b (out_h out_w) c -> b c out_h out_w"
        return x
    
    def get_dimension(self):
        return self.model.embed_dim
    
    def get_out_size(self, in_size):
        h, w = in_size
        return (h // self.model.patch_size, w // self.model.patch_size)
    
    def get_transform(self, in_size):
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485,0.456,0.406],
                std=[0.229,0.224,0.225]
            ),
            transforms.Resize(in_size),
        ])


# DINOv3 backbones from Hugging Face
class DinoV3Backbone(Backbone):
    def __init__(self, model_name):
        super(DinoV3Backbone, self).__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.processor = AutoImageProcessor.from_pretrained(model_name)

    def forward(self, x):
        outputs = self.model(pixel_values=x)
        last_hidden_state = outputs.last_hidden_state

        # The last_hidden_state contains class token, register tokens, and patch tokens.
        # We want only the patch tokens.
        # Format: [CLS] [REG]...[REG] [PATCH]...[PATCH]
        num_registers = self.model.config.num_register_tokens
        patch_embeddings = last_hidden_state[:, 1 + num_registers:, :]

        b, _, c = patch_embeddings.shape
        h, w = self.get_out_size((x.shape[2], x.shape[3]))
        # Reshape to (batch_size, height, width, channels) -> (batch_size, channels, height, width)
        patch_embeddings = patch_embeddings.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return patch_embeddings

    def get_dimension(self):
        return self.model.config.hidden_size

    def get_out_size(self, in_size):
        h, w = in_size
        patch_size = self.model.config.patch_size
        return (h // patch_size, w // patch_size)

    def get_transform(self, in_size):
        # DinoV2 get_transform uses ToTensor -> Normalize -> Resize. We follow this convention.
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.processor.image_mean,
                std=self.processor.image_std
            ),
            transforms.Resize(in_size, antialias=True),
        ])