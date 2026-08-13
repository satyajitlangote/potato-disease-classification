import tensorflow as tf
import numpy as np

# ---------------------------------------
# Configuration
# ---------------------------------------

MODEL_PATH = "potato_disease_model.keras"

IMG_SIZE = 224

# ---------------------------------------
# Load Model
# ---------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")

# ---------------------------------------
# Class Names
# ---------------------------------------

class_names = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

# ---------------------------------------
# Ask User for Image
# ---------------------------------------

image_path = input(
    "\nEnter potato leaf image path: "
)

# ---------------------------------------
# Load Image
# ---------------------------------------

image = tf.keras.utils.load_img(
    image_path,
    target_size=(IMG_SIZE, IMG_SIZE)
)

# Convert image to array

image_array = tf.keras.utils.img_to_array(
    image
)

# Add batch dimension

image_array = tf.expand_dims(
    image_array,
    axis=0
)

# ---------------------------------------
# Prediction
# ---------------------------------------

prediction = model.predict(
    image_array,
    verbose=0
)

# Get predicted class

predicted_index = np.argmax(
    prediction[0]
)

predicted_class = class_names[
    predicted_index
]

# Confidence

confidence = (
    prediction[0][predicted_index] * 100
)

# ---------------------------------------
# Display Result
# ---------------------------------------

print("\n===================================")
print("       POTATO DISEASE RESULT")
print("===================================")

print(
    "Disease     :",
    predicted_class
)

print(
    "Confidence  :",
    f"{confidence:.2f}%"
)

print("===================================")

# ---------------------------------------
# Display All Class Probabilities
# ---------------------------------------

print("\nClass Probabilities:")

for i, class_name in enumerate(class_names):

    probability = (
        prediction[0][i] * 100
    )

    print(
        f"{class_name}: {probability:.2f}%"
    )