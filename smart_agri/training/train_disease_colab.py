import json
import re
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "pillow"])

import numpy as np
import tensorflow as tf
from datasets import load_dataset
from tensorflow.keras import layers, models

print("TensorFlow version (use the same or newer on your PC):", tf.__version__)

IMG, BATCH, EPOCHS, FT_EPOCHS = 224, 32, 3, 2
AUTOTUNE = tf.data.AUTOTUNE

hf = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset")
print(hf)
# class names look like "Apple___Apple_scab"; strip any leading index digits defensively
class_names = [re.sub(r"^\d+", "", n) for n in hf["train"].features["label"].names]
print(len(class_names), "classes")

train_hf = hf["train"].shuffle(seed=42)
val_hf = hf["test"]


def make_ds(split, training):
    def gen():
        for ex in split:
            img = ex["image"].convert("RGB").resize((IMG, IMG))
            yield np.asarray(img, dtype=np.float32), np.int64(ex["label"])
    sig = (tf.TensorSpec((IMG, IMG, 3), tf.float32), tf.TensorSpec((), tf.int64))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if training:
        ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(AUTOTUNE)


train, val = make_ds(train_hf, True), make_ds(val_hf, False)

augment = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.1),
                               layers.RandomZoom(0.15), layers.RandomContrast(0.1)])
base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False

inp = layers.Input((IMG, IMG, 3))
x = augment(inp)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inp, out)

cb = [tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)]
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=EPOCHS, callbacks=cb)

# fine-tune the top 30 layers of the backbone
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=FT_EPOCHS, callbacks=cb)

loss, acc = model.evaluate(val)
print(f"\nVALIDATION ACCURACY: {acc:.4f}   <- write this number on your CNN slide")

model.save("disease_model.keras")
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

try:
    from google.colab import files
    files.download("disease_model.keras")
    files.download("class_names.json")
except ImportError:
    print("Not in Colab: files saved in the current folder.")