# 🥔 Potato Disease Detection

An automatic potato disease detection system built with Convolutional Neural Networks (CNN), TensorFlow, and Streamlit. Achieved 99.84% accuracy on test data.

## 📌 Overview

This project was developed as a Bachelor thesis at the University of Central Asia, Naryn campus, Kyrgyz Republic (2024). It addresses the critical need for early potato disease detection in Kyrgyzstan, where potatoes are the second most important crop after wheat.

The system classifies potato leaf images into disease categories using both binary and multiclass CNN models, deployed via an interactive Streamlit web application.

## 🚀 Features

- Binary classification: Healthy vs Diseased
- Multiclass classification: Early Blight, Late Blight, Healthy
- Interactive Streamlit web interface
- 99.84% accuracy on test dataset
- Actionable recommendations for each disease class

## 🛠️ Tech Stack

- Python 3.12
- TensorFlow / Keras
- Streamlit
- NumPy
- PIL (Pillow)
- CNN Architecture (ReLU, SoftMax, MaxPooling)

## ⚙️ Installation

git clone https://github.com/dianaorozek/potato-disease-detection.git
cd potato-disease-detection
pip install tensorflow streamlit pillow numpy
streamlit run myweb.py

## 📊 Results

- Accuracy: 99.84% on test dataset
- Metrics: Precision, Recall, F1-Score evaluated via confusion matrix
- Dataset: 2,152 annotated potato leaf images (Early Blight, Late Blight, Healthy)
- Training: 80% training, 10% validation, 10% testing
- Epochs: 100

## 📁 Project Structure

potato-disease-detection/
├── myweb.py                  - Streamlit web application
├── SaveModel.py              - Multiclass model prediction script
├── SaveModel_2.py            - Binary model prediction script
├── model.h5                  - Trained multiclass CNN model
├── Binary_Classifier.h5      - Trained binary CNN model
├── Report_Diana_docx.pdf     - Full thesis report
└── *.JPG                     - Sample potato leaf images

## 📄 License

MIT
