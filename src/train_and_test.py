import torch.nn as nn
import torch
from dataset import get_dataloader
from model_cnn import SimpleCIFAR10CNN
from sklearn.metrics import confusion_matrix, precision_score, recall_score, ConfusionMatrixDisplay
import argparse
from config import BEST_MODEL_PATH, LEARNING_CURVE_PATH, CLASSES, MAPPING, CONFUSION_MATRIX_PATH
import pandas as pd
import matplotlib.pyplot as plt


def plot_learning_curve(x, train, valid, path):
    plt.figure()
    plt.plot(x, train, label='Learning Curve - train')
    plt.plot(x, valid, label='Learning Curve - Validation')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Learning Curve')
    plt.savefig(path)


def evaluate(model,
             data_loader,
             criteria,
             save_figure=False):
    epoch_loss = 0
    epoch_accuracy = 0
    number_of_sample = 0
    model.eval()
    y = []
    model_predict = []
    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            output_batch = model(x_batch)
            loss = criteria(output_batch, y_batch)
            number_of_sample += len(y_batch)
            epoch_loss += loss.item() * len(y_batch)
            pred_batch = output_batch.argmax(1)
            epoch_accuracy += (pred_batch == y_batch).sum().item()
            y = y + y_batch.tolist()
            model_predict = model_predict + pred_batch.tolist()

    confu_matrix = confusion_matrix(y, model_predict)
    confu_matrix_df = pd.DataFrame(index=CLASSES, columns=CLASSES, data=confu_matrix)
    dis = ConfusionMatrixDisplay(confu_matrix)
    dis.plot()
    if save_figure:
        dis.figure_.savefig(CONFUSION_MATRIX_PATH)
    recall = recall_score(y, model_predict, average=None)
    recall_df = pd.Series(index=CLASSES, data=recall)
    precision = precision_score(y, model_predict, average=None)
    precision_df = pd.Series(index=CLASSES, data=precision)
    epoch_loss = epoch_loss / number_of_sample
    epoch_accuracy = epoch_accuracy / number_of_sample
    return epoch_loss, epoch_accuracy, confu_matrix_df, recall_df, precision_df


def train_one_epoch(train_loader, model, loss_function, optimizer):
    for x_batch, y_batch in train_loader:
        model.train()
        pred_batch = model(x_batch)
        loss = loss_function(pred_batch, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_and_save_model(number_of_epoch=5):
    plot_path = "outputs/"

    data = get_dataloader()
    train_loader = data['train']
    valid_loader = data['val']
    test_loader = data['test']
    loss_function = nn.CrossEntropyLoss()
    model = SimpleCIFAR10CNN()
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_epoch_loss = []
    train_epoch_accuracy = []
    validation_epoch_loss = []
    validation_epoch_accuracy = []

    best_acc = -0
    best_epoch = -1

    for i in range(number_of_epoch):
        train_one_epoch(train_loader,
                        model,
                        loss_function,
                        optimizer)

        epoch_loss, epoch_accuracy, _, __, ___ = evaluate(model,
                                                          train_loader,
                                                          loss_function)
        train_epoch_loss.append(epoch_loss)
        train_epoch_accuracy.append(epoch_accuracy)
        print(f'for {i} epoch, the loss on training set is {epoch_loss}, the epoch accuracy is {epoch_accuracy}')

        epoch_loss, epoch_accuracy, _, __, ___ = evaluate(model,
                                                          valid_loader,
                                                          loss_function)

        validation_epoch_loss.append(epoch_loss)
        validation_epoch_accuracy.append(epoch_accuracy)
        print(f'for {i} epoch, the loss on validation set is {epoch_loss}, the epoch accuracy is {epoch_accuracy}')

        if epoch_accuracy > best_acc:
            best_acc = epoch_accuracy
            best_epoch = i
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    print(f'the best model comes from epoch {best_epoch}, the accuracy is {best_acc}')
    print('saving the learning curve')
    plot_learning_curve(list(range(number_of_epoch)), train_epoch_accuracy, validation_epoch_accuracy,
                        LEARNING_CURVE_PATH)


def load_model_and_test():
    data = get_dataloader()
    test_data = data['test']
    model = SimpleCIFAR10CNN()
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.eval()

    loss_function = nn.CrossEntropyLoss()
    test_loss, test_accuracy, con_matrix, recall, precision = evaluate(model, test_data, loss_function,
                                                                       save_figure=True)
    print(f'on the test data, the loss is {test_loss}, accuracy is {test_accuracy}')
    print(f'the confuciont matrix is {con_matrix}')
    print(f'the recall is {recall}')
    print(f'the precision is {precision}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',
                        choices=['train', 'test'],
                        required=True,
                        help='Choose whether to train the model or test the saved best model')
    parser.add_argument('--epoch',
                        required=False,
                        help='number of epoch for the training process')

    args = parser.parse_args()
    if args.mode == 'train':
        if args.epoch:
            train_and_save_model(int(args.epoch))
        else:
            train_and_save_model()
    elif args.mode == 'test':
        load_model_and_test()

#
