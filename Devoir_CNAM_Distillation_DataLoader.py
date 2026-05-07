import os
import torchvision
from torchvision import transforms
from torchvision.datasets import STL10
from torch.utils.data import random_split


#Code non optimisé et copié.

class DataLoader():

    def __init__(self, device):
        self.DATASET_PATH = "./data"
        self.CHECKPOINT_PATH = "./saved_models/tutorial17"
        self.base_url = "https://raw.githubusercontent.com/phlippe/saved_models/main/tutorial17/"
        self.device = device
        self.pretrained_files = ["SimCLR.ckpt", "ResNet.ckpt", "tensorboards/SimCLR/events.out.tfevents.SimCLR",
                                 "tensorboards/classification/ResNet/events.out.tfevents.ResNet"]
        self.NUM_WORKERS = os.cpu_count()

        img_transforms = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


        #Split du jeu de donnnées pour que le fit n'est pas lieu sur les données déjà vues.
        self.train_img_data = STL10(root=self.DATASET_PATH, split='train', download=True, transform=img_transforms)
        self.test_img_data = STL10(root=self.DATASET_PATH, split='test', download=True, transform=img_transforms)

        full_train = self.train_img_data
        train_size = int(0.8 * len(full_train))
        val_size = len(full_train) - train_size
        train_set, val_set = random_split(full_train, [train_size, val_size])

        self.train_subset = train_set
        self.val_subset = val_set

        contrast_transforms = transforms.Compose([transforms.RandomHorizontalFlip(),
                                                  transforms.RandomResizedCrop(size=96),
                                                  transforms.RandomApply([
                                                      transforms.ColorJitter(brightness=0.5,
                                                                             contrast=0.5,
                                                                             saturation=0.5,
                                                                             hue=0.1)
                                                  ], p=0.8),
                                                  transforms.RandomGrayscale(p=0.2),
                                                  transforms.GaussianBlur(kernel_size=9),
                                                  transforms.ToTensor(),
                                                  transforms.Normalize((0.5,), (0.5,))
                                                  ])

        self.unlabeled_data = STL10(root=self.DATASET_PATH, split='unlabeled', download=True,
                               transform=ContrastiveTransformations(contrast_transforms, n_views=2))

        self.train_data_contrast = STL10(root=self.DATASET_PATH, split='train', download=True,
                                    transform=ContrastiveTransformations(contrast_transforms, n_views=2))


class ContrastiveTransformations(object):

    def __init__(self, base_transforms, n_views=2):
        self.base_transforms = base_transforms
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transforms(x) for i in range(self.n_views)]