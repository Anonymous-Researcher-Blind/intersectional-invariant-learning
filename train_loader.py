import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class AIFaceDataset(Dataset):
    def __init__(self, csv_path, root_dir, transform=None):
        """
        Args:
            csv_path (string): Path to the train.csv or test.csv file.
            root_dir (string): Directory with all the unzipped images (e.g., './dataset').
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.annotations = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    # Maps CSV folder names to actual folder names on disk
    PATH_REMAP = {
        'DMs/CommercialTools':          'DMs/CommercialTools_CelebAHQ_processed',
        'DMs/latent_diffusion':         'DMs/latent_diffusion_FFHQ',
        'DMs/Palette':                  'DMs/Palette_CelebAHQ',
        'DMs/StableDiffusion1.5':       'DMs/StableDiffusion1.5_wiki_processed_process',
        'DMs/StableDiffusion_Inpainting': 'DMs/StableDiffusion_Inpainting_wiki_processed_process',
        'GANs/MMD_GAN':                 'GANs/MMD_GAN_CelebA',
        'GANs/STGAN':                   'GANs/STGAN_CelebA',
        'GANs/stylegan3':               'GANs/stylegan3_T_FFHQU_processed',
        'GANs/StyleGAN2':               'GANs/StyleGAN2_FFHQ',
        'GANs/taming_transformer_VQGAN': 'GANs/taming_transformer:VQGAN',
    }

    def __getitem__(self, index, _depth=0):
        # 1. Correct the path from the CSV to your local file system
        img_relative_path = self.annotations.iloc[index, 0].replace('/AI_Face_imagesV2/', '')
        for csv_prefix, disk_prefix in self.PATH_REMAP.items():
            if img_relative_path.startswith(csv_prefix):
                img_relative_path = disk_prefix + img_relative_path[len(csv_prefix):]
                break
        img_path = os.path.join(self.root_dir, img_relative_path)

        # 2. Load the image — some transferred files are unreadable (corrupt,
        # not just missing); fall back to a different random sample rather
        # than crashing the whole run on one bad file.
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            if _depth >= 10:
                raise
            print(f"[AIFaceDataset] skipping unreadable image {img_path}: {e}")
            fallback_index = torch.randint(len(self), (1,)).item()
            return self.__getitem__(fallback_index, _depth=_depth + 1)

        # 3. Get labels
        y_label   = torch.tensor(int(self.annotations.loc[index, 'Target']))        # Fake=1, Real=0
        z_label   = torch.tensor(int(self.annotations.loc[index, 'Intersection']))  # 0-5 (Gender×SkinTone)
        age_label = torch.tensor(int(self.annotations.loc[index, 'Predicted Age'])) # 0-4 (Child/Youth/Adult/Middle/Senior)

        if self.transform:
            image = self.transform(image)

        return image, y_label, z_label, age_label

if __name__ == '__main__':
    data_transforms = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    train_set = AIFaceDataset(
        csv_path='dataset/Annotations/train_data.csv',
        root_dir='dataset/',
        transform=data_transforms
    )

    train_loader = DataLoader(
        dataset=train_set,
        batch_size=128,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )
