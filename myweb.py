import streamlit as st
from PIL import Image
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Input

# Load the trained models
multiclass_model_path = "C:/FYP/DataSingle/DataSingle/model.h5"
binary_model_path = "C:/FYP/Trainin_Binary/Binary_Classifier.h5"

multiclass_model = load_model(multiclass_model_path)
binary_model = load_model(binary_model_path)

# Define class labels based on your model's output for multiclass
class_labels_multiclass = ["Class PTH", "Class PTLB", "Class PTEB"]

# Define class labels based on your model's output for binary
class_labels_binary = ["Class Not Healthy", "Healthy"]

# Dictionary of recommendations for each disease class (for multiclass)
recommendations_multiclass = {
    "Class PTH": "Monitor the plant regularly and ensure proper irrigation and nutrient management.",
    "Class PTLB": "Remove affected leaves and apply appropriate fungicides to control Early Blight.",
    "Class PTEB": "Apply fungicides and remove affected plants to prevent the spread of Late Blight."
}

# Dictionary of recommendations for binary classification
recommendations_binary = {
    "Healthy": "No action required.",
    "Diseased": "Take appropriate measures to treat the disease."
}

# Function to preprocess the uploaded image
def preprocess_image(image_path):
    img = image.load_img(image_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Function to make predictions and return the predicted class label
def predict_disease(image_path, model, class_labels):
    img_array = preprocess_image(image_path)
    results = model.predict(img_array)
    if len(results[0]) == 1:  # Binary classification
        predicted_class_index = int(results[0][0] > 0.5)  # Threshold at 0.5
    else:  # Multiclass classification
        predicted_class_index = np.argmax(results)
    predicted_class_label = class_labels[predicted_class_index]
    return predicted_class_label

# Disease Identification Tool
def disease_identification_tool():
    st.title('Potato Disease Detection')
    st.write('Upload an image of a potato leaf to diagnose potential diseases.')
    st.write("")

    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_image is not None:
        try:
            # Save the uploaded image to a temporary location
            temp_image_path = "temp_image.jpg"
            with open(temp_image_path, "wb") as f:
                f.write(uploaded_image.read())

            # Display the uploaded image
            image = Image.open(temp_image_path)
            st.image(image, caption='Uploaded Image', use_column_width=True)
            st.write("")

            # Classification type selection
            classification_type = st.sidebar.selectbox("Select Classification Type", ["Multiclass", "Binary"])

            # Get the appropriate model and class labels
            if classification_type == "Multiclass":
                model = multiclass_model
                class_labels = class_labels_multiclass
                recommendations = recommendations_multiclass
            else:
                model = binary_model
                class_labels = class_labels_binary
                recommendations = recommendations_binary

            st.write("Classifying...")

            # Get the predicted class label
            predicted_class_label = predict_disease(temp_image_path, model, class_labels)
            st.write(f'Prediction: {predicted_class_label}')

            # Display recommendation based on the predicted disease class
            recommendation = recommendations.get(predicted_class_label, "No recommendation found.")
            st.write(f'Recommendation: {recommendation}')

        except Exception as e:
            st.write("Error processing image:", e)

def main():
    disease_identification_tool()

if __name__ == "__main__":
    main()
