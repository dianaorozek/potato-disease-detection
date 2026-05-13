import numpy as np
import pickle
from tensorflow.keras.preprocessing import image

# Load the trained model using pickle
with open('CNN_Classifier1', 'rb') as f:
    CNN_Classifier1 = pickle.load(f)

# Load and preprocess the test image
test_image = image.load_img('Data2/PotatoDataset_Single/PTEB.jpg', target_size=(64, 64))
test_image = image.img_to_array(test_image)
test_image = np.expand_dims(test_image, axis=0)

# Get predictions from the model
results = CNN_Classifier1.predict(test_image)

# Get the class label with the highest probability
predicted_class_index = np.argmax(results)

# Map the predicted index to the corresponding class label
if predicted_class_index == 0:
    print("Class PTH")
elif predicted_class_index == 1:
    print("Class PTLB")
elif predicted_class_index == 2:
    print("Class PTEB")
