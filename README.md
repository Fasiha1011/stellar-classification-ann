
# Stellar Classification Using Artificial Neural Networks (ANN)

## Project Overview

This project is an Artificial Neural Network (ANN)-based Stellar Classification System developed using Python and Flask.

The system predicts the type of astronomical object based on eight input features from the Stellar Classification Dataset – SDSS17.

The model classifies objects into three categories:

- GALAXY
- QSO
- STAR

A web-based interface allows users to enter astronomical measurements and receive predictions with confidence percentages.

## Dataset

**Dataset Name:** Stellar Classification Dataset – SDSS17

**Source:** Kaggle

https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17

The dataset contains astronomical observations collected from the Sloan Digital Sky Survey (SDSS).

## Input Features

The application uses the following eight features:

1. alpha
2. delta
3. u
4. g
5. r
6. i
7. z
8. redshift

## ANN Model Architecture

The Artificial Neural Network consists of:

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 8 | - |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Hidden Layer 3 | 32 | ReLU |
| Output Layer | 3 | Softmax |

**Optimizer:** Adam

**Loss Function:** Sparse Categorical Crossentropy

**Epochs:** 30

**Batch Size:** 32

## Technologies Used

- Python
- TensorFlow and Keras
- Flask
- NumPy
- Scikit-learn
- Joblib
- HTML
- CSS
- Docker
- Google Colab

## Project Features

- User-friendly web interface
- Eight astronomical input fields
- Input validation
- Data preprocessing using a saved imputer and scaler
- ANN-based stellar classification
- Prediction confidence percentage
- Results displayed on a separate webpage

## Project Structure

```text
stellar-classification-ann/
│
├── app.py
├── stellar_ann_model.keras
├── imputer.pkl
├── scaler.pkl
├── label_encoder.pkl
├── model_info.json
├── requirements.txt
├── Dockerfile
├── README.md
│
├── templates/
│   ├── index.html
│   └── result.html
│
└── static/
    └── style.css
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Fasiha1011/stellar-classification-ann.git
```

### 2. Open the Project Folder

```bash
cd stellar-classification-ann
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask Application

```bash
python app.py
```

### 5. Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## How to Use the Application

1. Open the Stellar Classification web application.
2. Enter the required astronomical feature values.
3. Click the Predict button.
4. The ANN model processes the input data.
5. The application displays the predicted class and confidence percentage.

## Model Performance

The original Lab Task 4 model achieved approximately **97.02% test accuracy**.

The saved model used by the Flask application was retrained using the same architecture and training settings. Its exact test accuracy is recorded in `model_info.json`.

## Deployment

The project includes a Dockerfile for container-based deployment.

The source code and required model files are available in this public GitHub repository.

## GitHub Repository

https://github.com/Fasiha1011/stellar-classification-ann

## Author

**Developed by:** Fasiha  
**Project:** Stellar Classification Using Artificial Neural Networks (ANN)  
**Purpose:** Academic Lab Assignment
