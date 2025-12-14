from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from torch.utils.data import Subset
from torchvision.transforms import (Resize,
                                    CenterCrop,
                                    RandomCrop,
                                    RandomResizedCrop,
                                    RandomHorizontalFlip,
                                    RandomVerticalFlip,
                                    RandomRotation,
                                    Normalize,
                                    ToTensor,
                                    Compose)


def get_transforms(train=True):
    if train:
        return Compose([
            Resize(32),
            RandomCrop(32,padding=4),
            RandomHorizontalFlip(0.5),
            ToTensor(),
            Normalize(mean = (0.4914, 0.4822, 0.4465),
                      std = (0.2470, 0.2435, 0.2616))])
    else:
        return Compose([
            Resize(32),
            ToTensor(),
            Normalize(mean = (0.4914, 0.4822, 0.4465),
                      std = (0.2470, 0.2435, 0.2616))])

def get_dataloader():
    data_train_original = datasets.CIFAR10(root='././data',
                                  train=True,
                                  download=True,
                                  transform=None)
    data_test = datasets.CIFAR10(root='././data',
                                 train=False,
                                 download=True,
                                 transform=get_transforms(train=False))
    train_size = int(len(data_train_original) * 0.8)
    valid_size = len(data_train_original) - train_size
    index_train, index_valid = random_split(range(len(data_train_original)), [train_size, valid_size])
    data_train = Subset(datasets.CIFAR10(root='data',
                                         train=True,
                                         download=False,
                                         transform=get_transforms(train=True)),
                        index_train)
    data_validation = Subset(datasets.CIFAR10(root='data',
                                              train=True,
                                              download=False,
                                              transform=get_transforms(train=False)),
                             index_valid)

    train_data_loader = DataLoader(data_train, batch_size=64, shuffle=True)
    validation_data_loader = DataLoader(data_validation, batch_size=64)
    test_data_loader = DataLoader(data_test, batch_size=64)
    return {
        "train": train_data_loader,
        "val": validation_data_loader,
        "test": test_data_loader,
    }

if __name__ == '__main__':
    data = get_dataloader()

    image, label = next(iter(data['test']))
    print(image.shape)
    print(label)
