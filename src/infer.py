from PIL import Image
from dataset import get_transforms
from model_cnn import SimpleCIFAR10CNN
from src.config import BEST_MODEL_PATH, MAPPING
import torch
import argparse

image_to_tensor = get_transforms(train=False)

def load_model_and_predict(image_path):
    model = SimpleCIFAR10CNN()
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.eval()

    img = Image.open(image_path).convert("RGB")
    img_tensor = image_to_tensor(img)
    img_tensor=img_tensor.unsqueeze(0)
    with torch.no_grad():
        predict = model(img_tensor)

    return MAPPING[predict.argmax().item()]

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--image')
    args = parser.parse_args()
    if args.image:
        print(f'The prediction of the picture is {load_model_and_predict(args.image)}')
    else:
        print('Specify the image path')





