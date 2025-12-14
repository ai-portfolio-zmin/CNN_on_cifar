CIFAR-10 Image Classification with CNN (PyTorch)

This project implements a Convolutional Neural Network (CNN) from scratch in PyTorch to classify images from the CIFAR-10 dataset. The goal is to demonstrate an end-to-end deep learning workflow: data loading, model design, training, evaluation, and inference — in a clean, portfolio-ready codebase.


Project Overview

Task: Multi-class image classification (10 classes)

Dataset: CIFAR-10 (60,000 RGB images, 32×32)

Framework: PyTorch

Model: Custom CNN (no pretrained models)

Best Validation Accuracy: 86.28%

Test Accuracy (best model): 84.84%

This project focuses on learning PyTorch fundamentals and building a realistic ML pipeline, rather than maximizing leaderboard performance.

Repository Structure
cifar/
├── src/
│   ├── dataset.py          # Data loading, transforms, dataloaders
│   ├── model_cnn.py        # CNN architecture
│   ├── train_and_test.py   # Training, validation, testing, evaluation
│   ├── infer.py            # Single-image inference script
│   ├── config.py           # Paths, class names, constants
│
├── outputs/
│   ├── best_model.pth      # Saved best model (by validation accuracy)
│   ├── confusion_matrix.png
│   ├── learning_curve.png
│
├── test_image/
│   └── test.jpg            # Example image for inference
│
├── requirements.txt
├── environment.yml
└── README.md

Dataset

CIFAR-10 contains 10 object classes:

airplane, automobile, bird, cat, deer,
dog, frog, horse, ship, truck

Training set: 50,000 images (80% train / 20% validation split)

Test set: 10,000 images

Data Augmentation (Training only)

Random crop with padding

Random horizontal flip

Normalization with CIFAR-10 mean/std

Validation and test sets use only resizing and normalization.


Model Architecture

The CNN consists of three convolutional blocks followed by a fully connected classifier:

Block 1: Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool

Block 2: Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool

Block 3: Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool

Classifier:

Flatten

Linear (2048 → 256)

ReLU

Dropout (0.5)

Linear (256 → 10)

Batch Normalization and Dropout are used for regularization.


Training Setup

Optimizer: Adam

Learning rate: 0.001

Batch size: 64

Epochs: 20

Loss: CrossEntropyLoss

Checkpointing: Best model saved based on validation accuracy

Training Curves

The following plot shows training and validation accuracy over epochs. The model converges smoothly with a small generalization gap, indicating mild and controlled overfitting.
![Learning Curve](outputs/learning_curve.png)


Test Set Evaluation (Best Model)

The best model (selected by validation accuracy) is evaluated once on the held-out test set.

Test loss: 0.4551

Test accuracy: 84.84%

This reflects strong generalization performance for a custom CNN trained from scratch on CIFAR-10.


Confusion Matrix (Test Set)

The confusion matrix below shows per-class prediction behavior on the test set.
![Confusion matrix](outputs/confusion_matrix.png)


Observations:

Vehicle classes (automobile, ship, truck, airplane) are classified with high accuracy.

Animal classes such as cat, dog, and bird are more frequently confused with each other.

This pattern is consistent with known CIFAR-10 class similarities.

Per-Class Metrics (Test Set)
Per-class Recall (Per-class Accuracy)
Class	Recall
airplane	0.862
automobile	0.910
bird	0.790
cat	0.634
deer	0.851
dog	0.764
frog	0.891
horse	0.913
ship	0.943
truck	0.926

Recall answers: "When the true label is this class, how often is it predicted correctly?"

Per-class Precision
Class	Precision
airplane	0.855
automobile	0.955
bird	0.805
cat	0.781
deer	0.821
dog	0.769
frog	0.887
horse	0.817
ship	0.890
truck	0.896

Precision answers: "When the model predicts this class, how often is it correct?"

Inference

Run inference on a single image using the saved best model:

python src/infer.py --image path/to/image.jpg

Example output:

The prediction of the picture is dog
How to Run
1. Setup environment
pip install -r requirements.txt

(or use environment.yml with conda)

2. Train the model
python src/train_and_test.py --mode train --epoch 20
3. Evaluate on test set
python src/train_and_test.py --mode test
4. Run inference
python src/infer.py --image test_image/test.jpg


Future Improvements

Add GPU (CUDA) support

Learning rate scheduling

Stronger data augmentation (e.g. ColorJitter, Cutout)

Deeper architecture or residual connections

Transfer learning with pretrained ResNet

FastAPI endpoint for deployment


Notes

This project was built as a learning-focused, portfolio-quality implementation to deeply understand PyTorch training loops, evaluation, and model analysis rather than relying on high-level frameworks.