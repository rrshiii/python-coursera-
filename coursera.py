import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# Task 1: Print the version of TensorFlow
print(f"TensorFlow Version: {tf.__version__}")

# --- Setup Placeholders (Assume these objects exist in your environment) ---
# test_datagen = ImageDataGenerator(rescale=1./255)
# train_generator = ... (already defined in your notebook)

# Task 2: Create a test_generator using the test_datagen object
# Replace 'test_dir' with your actual test data path
test_generator = test_datagen.flow_from_directory(
    'test_dir', 
    target_size=(224, 224), 
    batch_size=32, 
    class_mode='categorical', 
    shuffle=False
)

# Task 3: Print the length of the train_generator
print(f"Length of train_generator: {len(train_generator)}")

# Task 4: Print the summary of the model
# Assuming 'model' is your defined CNN or Transfer Learning model
model.summary()

# Task 5: Compile the model
model.compile(optimizer='adam', loss='categorical_error', metrics=['accuracy'])

# --- Visualization Helper Function ---
def plot_history(history, metric, title):
    plt.plot(history.history[metric])
    plt.plot(history.history[f'val_{metric}'])
    plt.title(title)
    plt.ylabel(metric.capitalize())
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.show()

# Task 6: Plot accuracy curves for training and validation sets (extract_feat_model)
plot_history(extract_feat_history, 'accuracy', 'Extract Features Model Accuracy')

# Task 7: Plot loss curves for training and validation sets (fine tune model)
plot_history(fine_tune_history, 'loss', 'Fine-Tuned Model Loss')

# Task 8: Plot accuracy curves for training and validation sets (fine tune model)
plot_history(fine_tune_history, 'accuracy', 'Fine-Tuned Model Accuracy')

# --- Prediction Helper Function ---
def plot_test_image(model, generator, index):
    img, label = generator[0] # Get first batch
    image = img[index]
    
    prediction = model.predict(np.expand_dims(image, axis=0))
    pred_class = np.argmax(prediction)
    true_class = np.argmax(label[index])
    
    plt.imshow(image)
    plt.title(f"True: {true_class}, Pred: {pred_class}")
    plt.axis('off')
    plt.show()

# Task 9: Plot a test image using Extract Features Model (index_to_plot = 1)
plot_test_image(extract_feat_model, test_generator, index=1)

# Task 10: Plot a test image using Fine-Tuned Model (index_to_plot = 1)
plot_test_image(fine_tune_model, test_generator, index=1)
