import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Concatenate, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

class AdvancedPCOSModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        
    def create_advanced_model(self, clinical_dim, num_classes):
        # Clinical data branch
        clinical_input = Input(shape=(clinical_dim,), name='clinical_input')
        clinical_dense = Dense(256, activation='relu')(clinical_input)
        clinical_dense = Dense(128, activation='relu')(clinical_dense)
        clinical_dense = Dense(64, activation='relu')(clinical_dense)
        
        # Image branch - Using pre-trained ResNet50
        image_input = Input(shape=(224, 224, 3), name='image_input')
        base_model = ResNet50(weights='imagenet', include_top=False, input_tensor=image_input)
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        image_features = GlobalAveragePooling2D()(base_model.output)
        image_dense = Dense(512, activation='relu')(image_features)
        image_dense = Dense(256, activation='relu')(image_dense)
        image_dense = Dense(128, activation='relu')(image_dense)
        
        # Fusion layer
        fused = Concatenate()([clinical_dense, image_dense])
        fused_dense = Dense(256, activation='relu')(fused)
        fused_dense = Dense(128, activation='relu')(fused_dense)
        
        # Output layers
        pcos_detection = Dense(1, activation='sigmoid', name='pcos_detection')(fused_dense)
        pcos_type = Dense(num_classes, activation='softmax', name='pcos_type')(fused_dense)
        
        model = Model(inputs=[clinical_input, image_input], 
                     outputs=[pcos_detection, pcos_type])
        
        return model
    
    def train_model(self, clinical_data, images, pcos_labels, type_labels):
        # Prepare data
        X_clinical_train, X_clinical_test, X_images_train, X_images_test, \
        y_pcos_train, y_pcos_test, y_type_train, y_type_test = train_test_split(
            clinical_data, images, pcos_labels, type_labels, 
            test_size=0.2, random_state=42, stratify=pcos_labels
        )
        
        # Scale clinical data
        X_clinical_train_scaled = self.scaler.fit_transform(X_clinical_train)
        X_clinical_test_scaled = self.scaler.transform(X_clinical_test)
        
        # Create model
        self.model = self.create_advanced_model(
            clinical_dim=clinical_data.shape[1],
            num_classes=len(np.unique(type_labels))
        )
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss={
                'pcos_detection': 'binary_crossentropy',
                'pcos_type': 'sparse_categorical_crossentropy'
            },
            metrics={
                'pcos_detection': ['accuracy', 'precision', 'recall'],
                'pcos_type': ['accuracy']
            },
            loss_weights={'pcos_detection': 1.0, 'pcos_type': 0.8}
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        # Train model
        history = self.model.fit(
            [X_clinical_train_scaled, X_images_train],
            [y_pcos_train, y_type_train],
            validation_data=([X_clinical_test_scaled, X_images_test], 
                           [y_pcos_test, y_type_test]),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        return history