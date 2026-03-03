import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import os

print("--- Starting Pneumonia Model Training ---")

# --- 1. Define Constants and Paths ---
DATA_DIR = 'data'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
VAL_DIR = os.path.join(DATA_DIR, 'val')

MODEL_SAVE_PATH = 'models/pneumonia_model.h5'
PLOT_SAVE_PATH = 'pneumonia_training_plot.png'

# Check if data directory exists
if not os.path.exists(DATA_DIR):
    print(f"ERROR: Data directory not found at '{DATA_DIR}'")
    print("Please download the Kaggle 'chest_xray' dataset, unzip it, and rename the folder to 'data'.")
    exit()

# Image and Training parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5  # Start with 5 (fast). Increase to 10 or 20 for better accuracy.
LEARNING_RATE = 1e-4

# --- 2. Set up Data Augmentation and Generators ---
print("Setting up data generators...")
# Keras's MobileNetV2 model expects input values in the range [-1, 1]
# The `preprocess_input` function handles this normalization.
train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Validation and Test generators only need normalization, not augmentation
val_test_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
)

# Flow data from directories
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'  # We have 2 classes: NORMAL, PNEUMONIA
)

val_generator = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# --- 3. Build the Model (Transfer Learning) ---
print("Building model...")
# Load MobileNetV2, pre-trained on ImageNet.
# `include_top=False` means we drop the final 1000-neuron classification layer
base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze the base model layers
base_model.trainable = False

# Create our new "head" model
# This "head" will be stacked on top of the "base"
head_model = base_model.output
head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
head_model = Flatten()(head_model)
head_model = Dense(128, activation="relu")(head_model)
head_model = Dropout(0.5)(head_model)
# Final output layer: 1 neuron with sigmoid (for binary classification)
head_model = Dense(1, activation="sigmoid")(head_model)

# Combine the base and the head
model = Model(inputs=base_model.input, outputs=head_model)

# --- 4. Compile the Model ---
print("Compiling model...")
optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(
    loss="binary_crossentropy",
    optimizer=optimizer,
    metrics=["accuracy"]
)

model.summary()

# --- 5. Train the Model ---
print(f"Training model for {EPOCHS} epochs...")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
    epochs=EPOCHS
)

# --- 6. Save the Model ---
print(f"Saving model to {MODEL_SAVE_PATH}...")
if not os.path.exists('models'):
    os.makedirs('models')
model.save(MODEL_SAVE_PATH)
print("Model saved successfully.")

# --- 7. Evaluate and Plot ---
print("Evaluating model on test set...")
test_generator.reset()
results = model.evaluate(test_generator)
print(f"Test Loss: {results[0]:.4f}")
print(f"Test Accuracy: {results[1] * 100:.2f}%")

# Plot training history
print(f"Saving training plot to {PLOT_SAVE_PATH}...")
plt.style.use("ggplot")
plt.figure()
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig(PLOT_SAVE_PATH)

print("\n--- Deep Learning Training Complete! ---")