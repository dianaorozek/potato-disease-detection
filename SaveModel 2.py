import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# Load the trained model
CNN_Classifier1 = load_model('Binary_Classifier.h5')

# Load and preprocess the test image
test_image = image.load_img('G.JPG', target_size=(64, 64))
test_image = image.img_to_array(test_image)
test_image = np.expand_dims(test_image, axis=0)

# Get predictions from the model
result = CNN_Classifier1.predict(test_image)

# Map the predicted result to the class label
predicted_class = "Class Not Healthy" if result <= 0.5 else "Healthy"

print(predicted_class)
