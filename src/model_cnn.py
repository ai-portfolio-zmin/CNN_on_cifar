from torch.nn import Sequential, ReLU, Conv2d, BatchNorm2d, Module, MaxPool2d, Linear, Dropout
import torch


class SimpleCIFAR10CNN(Module):

    def __init__(self):
        super().__init__()

        # block 1 3x32x32 ->32x16x16
        self.block1 = Sequential(Conv2d(3, 32, kernel_size=3, padding=1),
                                 BatchNorm2d(32),
                                 ReLU(),
                                 Conv2d(32, 32, kernel_size=3, padding=1),
                                 BatchNorm2d(32),
                                 ReLU(),
                                 MaxPool2d(2))

        # block 2 32x16x16 ->64x8x8
        self.block2 = Sequential(Conv2d(32, 64, kernel_size=3, padding=1),
                                 BatchNorm2d(64),
                                 ReLU(),
                                 Conv2d(64, 64, kernel_size=3, padding=1),
                                 BatchNorm2d(64),
                                 ReLU(),
                                 MaxPool2d(2))

        # block 3 64x8x8 -> 128x4x4
        self.block3 = Sequential(Conv2d(64, 128, kernel_size=3, padding=1),
                                 BatchNorm2d(128),
                                 ReLU(),
                                 Conv2d(128, 128, kernel_size=3, padding=1),
                                 BatchNorm2d(128),
                                 ReLU(),
                                 MaxPool2d(2))

        # output
        self.output = Sequential(Linear(128 * 4 * 4, 256),
                                 ReLU(),
                                 Dropout(0.5),
                                 Linear(256, 10))

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.flatten(start_dim=1)
        x = self.output(x)
        return x


if __name__ == '__main__':
    model = SimpleCIFAR10CNN()
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    print(y.shape)
