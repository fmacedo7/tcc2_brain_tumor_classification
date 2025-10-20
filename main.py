'''

import tensorflow as tf
print("TensorFlow version:", tf.__version__)

import keras
print("Keras version:", keras.__version__)

This is necessary in colab notebook to install the specific versions bellow

!pip uninstall -y tensorflow keras
!pip install tensorflow==2.11.0 keras==2.11.0
'''
# import system libs
import os
import time
import shutil
import pathlib
import itertools

# import data handling tools
import cv2
import numpy as np
import pandas as pd
import seaborn as sns
sns.set_style('darkgrid')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# import Deep learning Libraries
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.optimizers import Adam, Adamax
from keras.losses import categorical_crossentropy
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Activation, Dropout
from keras.layers.normalization.batch_normalization import (
    BatchNormalization,
)
from keras.callbacks import ReduceLROnPlateau
from keras.preprocessing.image import ImageDataGenerator
from keras import regularizers
from keras.regularizers import l1, l2
# Ignore Warnings
import warnings
warnings.filterwarnings("ignore")

print ('modules loaded')

#---------Create a dataframe from dataset-------------#

# Diretório onde estão as subpastas
base_dir = '/content/drive/MyDrive/ColabNotebooks/dataset'

# Lista das classes (doenças)
classes = ['1', '2', '3']

# Define as proporções de divisão (por exemplo, 80% treino, 10% teste, 10% validação)
train_ratio = 0.8
test_ratio = 0.1
val_ratio = 0.1

# Listas para armazenar os caminhos dos arquivos e suas etiquetas
train_filepaths = []
train_labels = []

test_filepaths = []
test_labels = []

val_filepaths = []
val_labels = []

# Loop através das subpastas e coleta os caminhos de arquivos e etiquetas
for disease in classes:
    source_dir = os.path.join(base_dir, disease)
    images = os.listdir(source_dir)

    # Divide as imagens em treino, teste e validação de forma estratificada
    train, test_val = train_test_split(images, shuffle=True, random_state=123, test_size=(1 - train_ratio), stratify=[disease] * len(images))
    test, val = train_test_split(test_val, shuffle=True, random_state=123, test_size=val_ratio / (test_ratio + val_ratio), stratify=[disease] * len(test_val))

    # Adiciona os caminhos de arquivos e etiquetas às listas correspondentes
    for image in train:
        train_filepaths.append(os.path.join(source_dir, image))
        train_labels.append(disease)
    for image in test:
        test_filepaths.append(os.path.join(source_dir, image))
        test_labels.append(disease)
    for image in val:
        val_filepaths.append(os.path.join(source_dir, image))
        val_labels.append(disease)

print("Criação das listas e divisão concluídas.")
print(len(train_filepaths))  # 80% do total de imagens
print(len(val_filepaths))    # 10% do total de imagens
print(len(test_filepaths))   # 10% do total de imagens

# Cria DataFrames para cada conjunto
train_data = {'filepaths': train_filepaths, 'labels': train_labels}
train_images = pd.DataFrame(train_data)

val_data = {'filepaths': val_filepaths, 'labels': val_labels}
val_images = pd.DataFrame(val_data)

test_data = {'filepaths': test_filepaths, 'labels': test_labels}
test_images = pd.DataFrame(test_data)

#Generate Images bellow

def create_data_generators(train_images, val_images, test_images, image_size=(224, 224), batch_size=32):
    """Creates and configures data generators for training, validation, and testing.

    This function takes pandas DataFrames containing file paths and labels for
    training, validation, and test sets. It then creates and configures
    `ImageDataGenerator` instances for each set, applying data augmentation
    to the training set.

    Args:
        train_images (pd.DataFrame): DataFrame with 'filepaths' and 'labels'
            for the training set.
        val_images (pd.DataFrame): DataFrame with 'filepaths' and 'labels' for
            the validation set.
        test_images (pd.DataFrame): DataFrame with 'filepaths' and 'labels' for
            the test set.
        image_size (tuple, optional): The target size for the images. Defaults
            to (224, 224).
        batch_size (int, optional): The batch size for the generators.
            Defaults to 32.

    Returns:
        tuple: A tuple containing the training, validation, and test data
            generators (`train_generator`, `val_generator`, `test_generator`).
    """
    input_shape = image_size + (3,)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        horizontal_flip=True,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        fill_mode='nearest'
    )

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_images,
        x_col='filepaths',
        y_col='labels',
        target_size=image_size,
        color_mode='rgb',
        class_mode='categorical',
        batch_size=batch_size,
        shuffle=True,
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    val_generator = val_datagen.flow_from_dataframe(
        dataframe=val_images,
        x_col='filepaths',
        y_col='labels',
        target_size=image_size,
        color_mode='rgb',
        class_mode='categorical',
        batch_size=batch_size,
        shuffle=False,
    )

    test_batch_size = min(80, len(test_images))

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_generator = test_datagen.flow_from_dataframe(
        dataframe=test_images,
        x_col='filepaths',
        y_col='labels',
        target_size=image_size,
        color_mode='rgb',
        class_mode='categorical',
        batch_size=test_batch_size,
        shuffle=False,
    )

    return train_generator, val_generator, test_generator

# Chamar a função com a ordem correta dos parâmetros
train_generator, val_generator, test_generator = create_data_generators(train_images, val_images, test_images)

#------------- Show some images from data generator -------------#

def show_images_with_labels(generator, num_images=25):
    """Displays a grid of images with their corresponding labels.

    This function takes a data generator and displays a grid of images
    sourced from it. Each image is titled with its predicted label. The number
    of images to display can be customized.

    Args:
        generator (keras.preprocessing.image.ImageDataGenerator): The data
            generator to source images from.
        num_images (int, optional): The number of images to display.
            Defaults to 25.
    """
    x, y = next(generator)
    class_labels = list(generator.class_indices.keys())

    plt.figure(figsize=(10, 10))
    for i in range(min(num_images, len(x))):
        plt.subplot(5, 5, i + 1)
        plt.imshow(x[i])
        predicted_label = class_labels[np.argmax(y[i])]
        plt.title(f"Label: {predicted_label}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

show_images_with_labels(train_generator)
'''
Label 1: Meningioma;
Label 2: Glioma;
Label 3: Pituitary Tumor
'''

#----------- Callbacks ------------#

class CustomCallback(tf.keras.callbacks.Callback):
    """A custom Keras callback for advanced training control.

    This callback provides several functionalities:
    - Prints training progress and performance at the end of each epoch.
    - Implements a patience-based learning rate reduction schedule.
    - Stores the best model weights based on validation loss.
    - Allows for early stopping based on a separate patience parameter.
    - Can prompt the user to continue training at a specified epoch.

    Attributes:
        model: The Keras model being trained.
        patience (int): Number of epochs with no improvement after which
            learning rate will be reduced.
        stop_patience (int): Number of epochs with no improvement after which
            training will be stopped.
        accuracy_threshold (float): The accuracy threshold to monitor.
        learning_rate_factor (float): Factor by which the learning rate will
            be reduced.
        batches (int): The number of batches in the training generator.
        epochs (int): The total number of epochs for training.
        ask_epoch (int): The epoch at which to ask the user for continuation.
        best_weights: Stores the weights of the model with the best validation loss.
        best_loss (float): The best validation loss observed so far.
        wait (int): Counter for patience.
    """
    def __init__(self, model, patience, stop_patience, accuracy_threshold, learning_rate_factor, batches, epochs, ask_epoch):
        """Initializes the CustomCallback.

        Args:
            model: The Keras model being trained.
            patience (int): Number of epochs with no improvement after which
                learning rate will be reduced.
            stop_patience (int): Number of epochs with no improvement after
                which training will be stopped.
            accuracy_threshold (float): The accuracy threshold to monitor.
            learning_rate_factor (float): Factor by which the learning rate
                will be reduced.
            batches (int): The number of batches in the training generator.
            epochs (int): The total number of epochs for training.
            ask_epoch (int): The epoch at which to ask the user for
                continuation.
        """
        super(CustomCallback, self).__init__()
        self.model = model
        self.patience = patience
        self.stop_patience = stop_patience
        self.accuracy_threshold = accuracy_threshold
        self.learning_rate_factor = learning_rate_factor
        self.batches = batches
        self.epochs = epochs
        self.ask_epoch = ask_epoch
        self.best_weights = None
        self.best_loss = float('inf')
        self.wait = 0

    def on_train_begin(self, logs=None):
        """Initializes and prints training parameters at the beginning of training.

        This method is called once at the beginning of the training process.
        It prints the total number of epochs, batch size, and the initial
        learning rate of the model's optimizer.

        Args:
            logs (dict, optional): Currently unused in Keras. Defaults to None.
        """
        print("Training has started.")
        print(f"Number of epochs: {self.epochs}")
        print(f"Batch size: {self.batches}")
        print(f"Learning rate: {tf.keras.backend.get_value(self.model.optimizer.lr)}")
        if self.model.optimizer:
            print(f"Learnig rate: {self.model.optimizer.learning_rate.numpy()}")
        else:
            print("Warning: Optimizer not yet compiled.")

    def on_epoch_begin(self, epoch, logs=None):
        """Records the start time at the beginning of each epoch.

        Args:
            epoch (int): The index of the current epoch.
            logs (dict, optional): Currently unused in Keras. Defaults to None.
        """
        self.start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        """Performs actions at the end of each epoch.

        This method is called at the end of each epoch and is responsible for:
        - Logging training and validation metrics.
        - Checking for improvement in validation loss and updating best weights.
        - Reducing the learning rate if validation loss plateaus.
        - Prompting the user for continuation at a specific epoch.
        - Stopping training early if validation loss does not improve for a
          set number of epochs.
        - Printing the duration of the epoch.

        Args:
            epoch (int): The index of the current epoch.
            logs (dict, optional): Dictionary of logs containing metrics like
                loss, accuracy, val_loss, etc. Defaults to None.
        """
        current_loss = logs.get('loss')
        current_accuracy = logs.get('accuracy')
        val_loss = logs.get('val_loss')
        val_accuracy = logs.get('val_accuracy')

        print(f"\nEpoch {epoch + 1}/{self.epochs}")
        print(f"Training Loss: {current_loss:.4f} | Training Accuracy: {current_accuracy:.4f}")
        print(f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_accuracy:.4f}")

        improvement = (self.best_loss - val_loss) / self.best_loss * 100
        print(f"Loss Improvement: {improvement:.2f}%")

        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_weights = self.model.get_weights()
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                learning_rate = tf.keras.backend.get_value(self.model.optimizer.lr)
                new_learning_rate = learning_rate * self.learning_rate_factor
                tf.keras.backend.set_value(self.model.optimizer.lr, new_learning_rate)
                print(f"Learning Rate reduced to {new_learning_rate}")
                self.wait = 0

        if epoch + 1 == self.ask_epoch:
            user_input = input("Do you want to continue training? (yes/no): ")
            if user_input.lower() != 'yes' or 'y' or 'Yes' or 'Y' or 'YES':
                self.model.set_weights(self.best_weights)
                self.model.stop_training = True
                print("Training interrupted by user input.")

        if self.wait >= self.stop_patience:
            self.model.set_weights(self.best_weights)
            self.model.stop_training = True
            print(f"Training stopped due to no improvement for {self.stop_patience} epochs.")

        epoch_duration = time.time() - self.start_time
        print(f"Epoch Duration: {epoch_duration:.2f} seconds")

    def on_train_end(self, logs=None):
        """Prints the total training duration at the end of training.

        Args:
            logs (dict, optional): Currently unused in Keras. Defaults to None.
        """
        total_duration = time.time() - self.start_time
        print(f"Total Training Duration: {total_duration:.2f} seconds")
        print("Training has ended.")

#--------- Training History ---------#

def plot_training_history(history):
    """Plots the training and validation history of a Keras model.

    This function generates two plots: one for training and validation loss,
    and another for training and validation accuracy. It also annotates the
    plots with the best epoch for both metrics.

    Args:
        history (keras.callbacks.History): The history object returned by the
            `fit` method of a Keras model.
    """
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']

    # Verificando se val_loss e val_accuracy não estão vazios antes de usar index()
    if val_loss and val_accuracy:
        best_epoch = val_loss.index(min(val_loss)) + 1
        best_accuracy_epoch = val_accuracy.index(max(val_accuracy)) + 1

        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.plot(range(1, len(loss) + 1), loss, label='Treinamento')
        plt.plot(range(1, len(val_loss) + 1), val_loss, label='Validação')
        plt.scatter(best_epoch, min(val_loss), color='red', label=f'Melhor Época ({best_epoch})', zorder=5)
        plt.annotate(f"{min(val_loss):.4f}", (best_epoch, min(val_loss)), textcoords="offset points", xytext=(0,10), ha='center', color='red')
        plt.xlabel('Época')
        plt.ylabel('Perda')
        plt.legend()
        plt.title('Histórico de Perda')

        plt.subplot(1, 2, 2)
        plt.plot(range(1, len(accuracy) + 1), accuracy, label='Treinamento')
        plt.plot(range(1, len(val_accuracy) + 1), val_accuracy, label='Validação')
        plt.scatter(best_accuracy_epoch, max(val_accuracy), color='green', label=f'Melhor Época ({best_accuracy_epoch})', zorder=5)
        plt.annotate(f"{max(val_accuracy):.4f}", (best_accuracy_epoch, max(val_accuracy)), textcoords="offset points", xytext=(0,10), ha='center', color='green')
        plt.xlabel('Época')
        plt.ylabel('Precisão')
        plt.legend()
        plt.title('Histórico de Precisão')

        plt.tight_layout()
        plt.show()
    else:
        print("Erro: Os dados de validação não estão presentes no histórico.")

#Data reading
try:
    batch_size = 40
    train_generator, test_generator, val_generator = create_data_generators(train_images, test_images, val_images)
    print("Data generators criados com sucesso.")
except NameError as ne:
    print(f"Erro de nome: {ne}. Verifique se todas as variáveis estão definidas corretamente.")
except SyntaxError as se:
    print(f"Erro de sintaxe: {se}. Verifique a sintaxe do seu código.")
except FileNotFoundError as fnfe:
    print(f"Erro de arquivo não encontrado: {fnfe}. Verifique os caminhos dos arquivos.")
except Exception as e:
    print(f"Erro inesperado: {e}. Detalhes do erro:", type(e).__name__, e)

#--------- Creating Xception Pre-trained Model ------------#

img_size = (224, 224)
channels = 3
img_shape = (img_size[0], img_size[1], channels)
class_count = len(train_generator.class_indices)

base_model = tf.keras.applications.Xception(
    include_top=False,
    weights="imagenet",
    input_shape=img_shape,
    pooling='max'
)

model = Sequential([
    base_model,
    BatchNormalization(axis=-1, momentum=0.99, epsilon=0.001),
    Dense(256, kernel_regularizer=l2(0.016), activity_regularizer=l1(0.006),
          bias_regularizer=l1(0.006), activation='relu'),
    Dropout(rate=0.45, seed=123),
    Dense(class_count, activation='softmax')
])

# Otimizador com taxa de aprendizado mais agressiva
opt = keras.optimizers.Adam(learning_rate=1e-4)

# model.compile(Adamax(learning_rate=0.004), loss='categorical_crossentropy', metrics=['accuracy'])
model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])#

print(base_model.output_shape)

model.summary()

#Callbacks Parameters

def on_train_begin(self, logs=None):
    """Sets the learning rate at the beginning of training.

    This function is intended to be used as a callback to set the learning rate
    of the model's optimizer to a specific value at the start of the training
    process.

    Args:
        self: An object that has a `model` attribute with an optimizer.
        logs (dict, optional): Currently unused in Keras. Defaults to None.
    """
    tf.keras.backend.set_value(self.model.optimizer.lr, 1e-4)
    print("Training has started.")
    print(f"Initial Learning rate: {tf.keras.backend.get_value(self.model.optimizer.lr)}")

batch_size = 40
epochs = 40
patience = 1
stop_patience = 3
threshold = 0.9
factor = 0.5
ask_epoch = 5
batches = int(np.ceil(len(train_generator.labels) / batch_size))

# Custom Callback
custom_callback = CustomCallback(
    model=model,
    patience=patience,
    stop_patience=stop_patience,
    learning_rate_factor=factor,
    batches=batches,
    epochs=epochs,
    ask_epoch=ask_epoch,
    accuracy_threshold=threshold
)

# ReduceLROnPlateau Callback
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

callbacks = [custom_callback, reduce_lr]

#Training Models
history = model.fit(
    x=train_generator,
    epochs=epochs,
    verbose=1,
    callbacks=callbacks,
    validation_data=val_generator,
    validation_steps=None,
    shuffle=False
)

#Evaluete Model

def calculate_custom_batch_size(test_data_length, max_batch_size=80):
    """Calculates a custom batch size based on the length of the test data.

    This function finds the largest divisor of the `test_data_length` that is
    less than or equal to the `max_batch_size`. This is useful for ensuring
    that the test data can be evenly divided into batches.

    Args:
        test_data_length (int): The total number of samples in the test data.
        max_batch_size (int, optional): The maximum allowed batch size.
            Defaults to 80.

    Returns:
        int: The calculated custom batch size. Returns 1 if no suitable
            divisor is found.
    """
    for divisor in range(1, test_data_length + 1):
        if test_data_length % divisor == 0 and test_data_length // divisor <= max_batch_size:
            return test_data_length // divisor

    return 1  # Valor de fallback, caso nenhum divisor adequado seja encontrado

def evaluate_model_with_generator(model, data_generator, name):
    """Evaluates the model using a data generator and prints the results.

    This function takes a trained Keras model and a data generator, evaluates
    the model's performance on the data provided by the generator, and prints
    the resulting loss and accuracy.

    Args:
        model (keras.Model): The Keras model to be evaluated.
        data_generator (keras.preprocessing.image.ImageDataGenerator): The
            data generator for the evaluation set.
        name (str): The name of the dataset being evaluated (e.g.,
            "Training", "Validation", "Test").
    """
    loss, accuracy = model.evaluate(data_generator, verbose=0)
    print(f"{name} - Loss: {loss:.4f} - Accuracy: {accuracy:.4f}")

# Calcular o tamanho de lote personalizado com base no número de imagens de teste
custom_batch_size = calculate_custom_batch_size(len(test_images))

# Avaliar o modelo nos conjuntos de treinamento, validação e teste
evaluate_model_with_generator(model, train_generator, "Treinamento")
evaluate_model_with_generator(model, val_generator, "Validação")
evaluate_model_with_generator(model, test_generator, "Teste (Custom Batch Size)")

#Confusion Matrix (Not tested yet)

# prompt: generate a confuse matrix function

def plot_confusion_matrix(cm, classes,
                          normalize=False,
                          title='Confusion matrix',
                          cmap=plt.cm.Blues):
    """Prints and plots the confusion matrix.

    Normalization can be applied by setting `normalize=True`.

    Args:
        cm (numpy.ndarray): The confusion matrix to be plotted.
        classes (list): A list of class names for the labels.
        normalize (bool, optional): Whether to normalize the confusion
            matrix. Defaults to False.
        title (str, optional): The title for the plot. Defaults to
            'Confusion matrix'.
        cmap (matplotlib.colors.Colormap, optional): The colormap to use
            for the plot. Defaults to plt.cm.Blues.
    """
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    print(cm)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j],
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')


# Assuming you have your test data and predicted labels
Y_pred = model.predict(test_generator)
y_pred = np.argmax(Y_pred, axis=1)
print('Confusion Matrix')
cm = confusion_matrix(test_generator.classes, y_pred)
plot_confusion_matrix(cm, classes=['1', '2', '3'])
plt.show()