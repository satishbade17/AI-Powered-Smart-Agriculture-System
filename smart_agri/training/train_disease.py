"""Plant disease CNN (MobileNetV2 transfer learning) on PlantVillage.

Dataset: https://www.kaggle.com/datasets/emmarex/plantdisease  (or the 'color' folder of PlantVillage)
Arrange as:  data/plantvillage/<ClassName>/*.jpg
Run:         python training/train_disease.py --epochs 8
Outputs:     models/disease_model.keras, models/class_names.json, models/confusion_matrix.png
"""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "plantvillage"))
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--img", type=int, default=224)
a = ap.parse_args()

common = dict(validation_split=.2, seed=42, image_size=(a.img, a.img), batch_size=a.batch)
train = tf.keras.utils.image_dataset_from_directory(a.data, subset="training", **common)
val = tf.keras.utils.image_dataset_from_directory(a.data, subset="validation", **common)
class_names = train.class_names
print(len(class_names), "classes")
AUTOTUNE = tf.data.AUTOTUNE
train, val = train.prefetch(AUTOTUNE), val.prefetch(AUTOTUNE)

augment = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(.1),
                               layers.RandomZoom(.15), layers.RandomContrast(.1)])
base = tf.keras.applications.MobileNetV2(input_shape=(a.img, a.img, 3), include_top=False, weights="imagenet")
base.trainable = False

inp = layers.Input((a.img, a.img, 3))
x = augment(inp)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(.3)(x)
out = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cb = [tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
model.fit(train, validation_data=val, epochs=a.epochs, callbacks=cb)

# fine-tune the top of the backbone
base.trainable = True
for l in base.layers[:-30]:
    l.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=max(2, a.epochs // 3), callbacks=cb)

loss, acc = model.evaluate(val)
print(f"validation accuracy: {acc:.4f}")

# confusion matrix
try:
    from sklearn.metrics import confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yt, yp = [], []
    for xb, yb in val:
        yt += yb.numpy().tolist()
        yp += model.predict(xb, verbose=0).argmax(1).tolist()
    cm = confusion_matrix(yt, yp)
    plt.figure(figsize=(10, 9)); plt.imshow(cm, cmap="Greens"); plt.title("Confusion matrix")
    plt.colorbar(); plt.savefig(ROOT / "models" / "confusion_matrix.png", dpi=120, bbox_inches="tight")
except Exception as e:  # matplotlib optional
    print("skipped confusion matrix:", e)

model.save(ROOT / "models" / "disease_model.keras")
(ROOT / "models" / "class_names.json").write_text(json.dumps(class_names))
print("saved models/disease_model.keras")
