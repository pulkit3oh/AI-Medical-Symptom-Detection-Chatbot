import tensorflow as tf
import os
import hashlib
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import regularizers

# =========================
# SETTINGS
# =========================
img_size = 224
batch_size = 16
data_path = 'CHATBOT/data/images/'

CLEAN_DATASET = True

# =========================
# DATA CLEANING (UNCHANGED)
# =========================
def clean_and_rename_images(folder):
    valid_ext = ('.jpg', '.jpeg', '.png')
    seen_hashes = set()
    total = 0
    removed = 0

    for root, dirs, files in os.walk(folder):
        if root == folder:
            continue

        count = 0

        for file in files:
            file_path = os.path.join(root, file)

            if not file.lower().endswith(valid_ext):
                os.remove(file_path)
                removed += 1
                continue

            try:
                img = Image.open(file_path)
                img.verify()

                with open(file_path, 'rb') as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()

                if file_hash in seen_hashes:
                    os.remove(file_path)
                    removed += 1
                    continue

                seen_hashes.add(file_hash)

                class_name = os.path.basename(root)
                new_name = f"{class_name}_{count}.jpg"
                new_path = os.path.join(root, new_name)

                while os.path.exists(new_path):
                    count += 1
                    new_name = f"{class_name}_{count}.jpg"
                    new_path = os.path.join(root, new_name)

                os.rename(file_path, new_path)

                count += 1
                total += 1

            except:
                os.remove(file_path)
                removed += 1

    print(f"\n✅ Total Valid Images: {total}")
    print(f"❌ Removed Files: {removed}")
    print("🎯 Renaming completed successfully!")

if CLEAN_DATASET:
    print("🔄 Cleaning & Renaming Dataset...")
    clean_and_rename_images(data_path)
else:
    print("⏭️ Skipping cleaning step.")

# =========================
# 🔥 STRONG DATA AUGMENTATION (IMPROVED)
# =========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=40,          # increased
    zoom_range=0.4,             # increased
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7,1.3], # NEW
    fill_mode='nearest'
)

train_data = train_datagen.flow_from_directory(
    data_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    data_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

print("\nClass Indices:", train_data.class_indices)
print("Total Training Images:", train_data.samples)
print("Total Validation Images:", val_data.samples)

# =========================
# MODEL
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# 🔥 PARTIAL UNFREEZE (BIG IMPROVEMENT)
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    layer.trainable = True

# =========================
# 🔥 IMPROVED CLASSIFIER HEAD
# =========================
x = base_model.output
x = GlobalAveragePooling2D()(x)

x = BatchNormalization()(x)   # NEW

x = Dense(256, activation='relu',
          kernel_regularizer=regularizers.l2(0.001))(x)
x = Dropout(0.6)(x)           # increased

x = Dense(128, activation='relu',
          kernel_regularizer=regularizers.l2(0.001))(x)
x = Dropout(0.5)(x)

predictions = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# =========================
# COMPILE
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# CALLBACKS (UPGRADED)
# =========================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=4,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "best_skin_model.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(   # NEW
    monitor='val_loss',
    factor=0.3,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

# =========================
# TRAIN
# =========================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,   # increased
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# =========================
# SAVE
# =========================
model.save("skin_model.keras")

print("\n✅ Model Training Complete & Saved!")