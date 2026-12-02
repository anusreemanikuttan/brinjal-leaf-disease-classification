# Brinjal Leaf Disease Classification

Image classification of brinjal leaves using **MobileNetV2 Transfer Learning** with TensorFlow and Keras.

## Overview

This project uses a pre-trained MobileNetV2 model to classify brinjal leaf images into disease categories. Transfer learning is applied by adapting ImageNet-pretrained weights to the brinjal leaf dataset.

**Test Accuracy: 96.37%**

## Dataset

- **Source:** Kaggle
- **Dataset:** [Brinjal Leaf Dataset](https://www.kaggle.com/datasets/mdrezaulkarimkyau/brinjal-leaf-dataset)
- **Training images:** 2,216
- **Testing images:** 633
- **Total images:** 2,849
- **Input image size:** 224 × 224 pixels

The dataset can be downloaded directly from Kaggle using the link provided above.

## Model Architecture

- **Base model:** MobileNetV2
- **Pre-trained weights:** ImageNet
- **Approach:** Transfer Learning
- **Framework:** TensorFlow / Keras
- **Input shape:** 224 × 224 × 3

## Workflow

1. Load and organize the brinjal leaf image dataset.
2. Split the dataset into training and testing sets.
3. Resize and preprocess images for MobileNetV2.
4. Load MobileNetV2 with ImageNet weights.
5. Add a classification head for the target classes.
6. Train and evaluate the model.
7. Save the trained model in Keras format.

## Results

| Metric | Value |
|---|---:|
| Test Accuracy | **96.37%** |
| Training Images | 2,216 |
| Testing Images | 633 |


## Tech Stack

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Model File

The trained model is saved as `brinjal_disease_model.keras`.

## 🌱 Explore the Project

Curious about how it works? Take a look through the notebooks, explore the model implementation, and see how MobileNetV2 performs on brinjal leaf images.

⭐ If you find this project interesting, consider giving the repository a star!

