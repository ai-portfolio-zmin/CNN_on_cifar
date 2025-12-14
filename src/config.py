BEST_MODEL_PATH = "../outputs/best_model.pth"
CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]
MAPPING = dict(zip(list(range(10)), CLASSES))
CONFUSION_MATRIX_PATH = "../outputs/confusion_matrix.png"
LEARNING_CURVE_PATH = "../outputs/learning_curve.png"
