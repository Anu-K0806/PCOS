from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_image_augmentation():
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest',
        preprocessing_function=lambda x: x/255.0
    )