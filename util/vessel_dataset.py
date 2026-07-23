import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode, Normalize, ToTensor

def create_image_only_path(base_path, dataset_name):
    possible_paths = [
        os.path.join(base_path, dataset_name.lower()),
        os.path.join(base_path, dataset_name.capitalize()),
        os.path.join(base_path, dataset_name.upper())
    ]
    
    image_path = None
    for path in possible_paths:
        if os.path.exists(path):
            image_path = path
            break
            
    if image_path is None:
        return []
        
    item_list = os.listdir(image_path)
    image_item = [os.path.join(image_path, i) for i in item_list]
    return image_item


class VesselDataset(Dataset):
    def __init__(self, base_path, crop_size=224, scale=(0.2, 1.0),
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        
        arcade_images  = create_image_only_path(base_path, "arcade")
        cadica_images  = create_image_only_path(base_path, "cadica")
        stenosis_images = create_image_only_path(base_path, "stenosis")
        syntax_images  = create_image_only_path(base_path, "syntax")
        xcad_images    = create_image_only_path(base_path, "xcad")

        self.image_list = arcade_images + cadica_images + stenosis_images + syntax_images + xcad_images

        self.crop_size = crop_size
        self.scale = scale
        self.ratio = (3/4, 4/3)
        self.normalize = Normalize(mean=mean, std=std)
        self.to_tensor = ToTensor()

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_path = self.image_list[idx]
        image = Image.open(img_path).convert("RGB")

        i, j, h, w = transforms.RandomResizedCrop.get_params(
            image, scale=self.scale, ratio=self.ratio
        )
        image = F.resized_crop(image, i, j, h, w, size=(self.crop_size, self.crop_size), interpolation=InterpolationMode.BICUBIC)

        if random.random() < 0.5:
            image = F.hflip(image)
        
        image = self.to_tensor(image)
        image = self.normalize(image)

        dummy_filter = torch.zeros((1, self.crop_size, self.crop_size), dtype=torch.float32)

        return image, dummy_filter, 0