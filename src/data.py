"""Dataset i transformacje."""
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .corruptions import corrupt

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

TRAIN_TF = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(0.2, 0.2, 0.2),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
RESIZE = T.Compose([T.Resize(256), T.CenterCrop(224)])
NORMALIZE = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def open_rgb(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class Leaves(Dataset):
    def __init__(self, samples, train=False, corruption=None):
        self.samples, self.train, self.corruption = samples, train, corruption

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = open_rgb(path)
        if self.train:
            return TRAIN_TF(img), label
        img = RESIZE(img)
        if self.corruption:  # zakłócamy po przeskalowaniu: ta sama siła dla każdego zdjęcia
            img = corrupt(img, *self.corruption, seed=i)
        return NORMALIZE(img), label


def loader(samples, batch_size, train=False, corruption=None, workers=2):
    return DataLoader(Leaves(samples, train, corruption), batch_size=batch_size,
                      shuffle=train, num_workers=workers)
