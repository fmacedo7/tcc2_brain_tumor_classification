# Brain Tumor Classification

This repository contains a Python script for training a deep learning model to classify brain tumors from medical images. The model is built using TensorFlow and Keras and leverages the Xception architecture for transfer learning.

## Purpose

The primary goal of this project is to provide a tool for researchers and developers to train and evaluate a brain tumor classification model. The script includes functionalities for:

-   Loading and preprocessing image data.
-   Data augmentation to improve model generalization.
-   A custom Keras callback for advanced training control, including learning rate scheduling and early stopping.
-   Plotting training history to visualize model performance.
-   Evaluating the model on a test set and generating a confusion matrix.

## Setup

### Prerequisites

-   Python 3.x
-   TensorFlow 2.x
-   Keras 2.x
-   OpenCV
-   NumPy
-   Pandas
-   Seaborn
-   Matplotlib
-   Scikit-learn

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/your-repository.git
    ```
2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: A `requirements.txt` file is not included in the repository, but you can create one with the libraries listed above.)*

## Usage

1.  **Prepare your dataset:** Organize your images into subdirectories, with each subdirectory representing a different class of brain tumor (e.g., 'Meningioma', 'Glioma', 'Pituitary Tumor').

2.  **Update the `base_dir` variable:** In `main.py`, set the `base_dir` variable to the path of your dataset directory.

3.  **Run the script:**
    ```bash
    python main.py
    ```

The script will then:

-   Load and split the data into training, validation, and test sets.
-   Create data generators with data augmentation.
-   Build and compile the Xception-based model.
-   Train the model using the custom callback.
-   Evaluate the model on the test set.
-   Display the training history and a confusion matrix.
