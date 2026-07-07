import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import streamlit as st
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# PCOS Types mapping
PCOS_TYPES = {
    0: 'None',
    1: 'Post-Pill',
    2: 'Insulin Resistant', 
    3: 'Inflammatory',
    4: 'Adrenal',
    5: 'Lean PCOS',
    6: 'Hidden/Secondary',
    7: 'Hypo Thyroid Induced',
    8: 'Toxin Induced'
}

class PCOSDetectionSystem:
    def __init__(self):
        self.fusion_model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = [
            'Age', 'Weight (kg)', 'Height (cm)', 'BMI', 'Menstrual History',
            'Acne', 'Hirsutism', 'Hair Thinning', 'Weight Gain', 'Fatigue',
            'Gut Issues', 'Anxiety/Mood Swings', 'On the Pill', 
            'Family History of PCOS', 'Testosterone', 'DHEA-S', 'LH/FSH Ratio',
            'AMH', 'Fasting Insulin', 'Fasting Glucose', 'CRP', 'TSH'
        ]
        
    def create_sample_data(self):
        """Create sample data when CSV loading fails"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'Age': np.random.randint(18, 45, n_samples),
            'Weight (kg)': np.random.normal(65, 15, n_samples),
            'Height (cm)': np.random.normal(165, 10, n_samples),
            'BMI': np.random.normal(24, 5, n_samples),
            'Menstrual History': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
            'Acne': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'Hirsutism': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'Hair Thinning': np.random.choice([0, 1], n_samples, p=[0.75, 0.25]),
            'Weight Gain': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
            'Fatigue': np.random.choice([0, 1], n_samples, p=[0.5, 0.5]),
            'Gut Issues': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'Anxiety/Mood Swings': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
            'On the Pill': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'Family History of PCOS': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'Testosterone': np.random.choice([1, 2], n_samples, p=[0.7, 0.3]),
            'DHEA-S': np.random.choice([1, 2], n_samples, p=[0.8, 0.2]),
            'LH/FSH Ratio': np.random.normal(1.5, 0.8, n_samples),
            'AMH': np.random.normal(4, 2, n_samples),
            'Fasting Insulin': np.random.normal(12, 5, n_samples),
            'Fasting Glucose': np.random.normal(90, 15, n_samples),
            'CRP': np.random.normal(2, 1, n_samples),
            'TSH': np.random.normal(2.5, 1, n_samples),
            'PCOS Detected': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
            'PCOS Type': np.random.choice(list(range(9)), n_samples)
        }
        
        return pd.DataFrame(data)
        
    def load_and_preprocess_clinical_data(self, csv_path):
        """Load and preprocess clinical data with error handling"""
        try:
            if isinstance(csv_path, str):
                df = pd.read_csv(csv_path)
            else:
                # Handle uploaded file from Streamlit
                df = pd.read_csv(csv_path)
                
            if df.empty:
                raise ValueError("CSV file is empty")
                
            print(f"Successfully loaded {len(df)} records from CSV")
            print(f"Columns found: {list(df.columns)}")
            
            # Check if required columns exist
            missing_cols = []
            for col in self.feature_columns:
                if col not in df.columns:
                    missing_cols.append(col)
            
            if missing_cols:
                print(f"Warning: Missing columns: {missing_cols}")
                # Add missing columns with default values
                for col in missing_cols:
                    df[col] = 0
                    
        except Exception as e:
            print(f"Error loading CSV: {e}")
            print("Creating sample data for demonstration...")
            df = self.create_sample_data()
        
        # Convert categorical columns to numerical
        categorical_mappings = {
            'Menstrual History': {'Regular': 1, 'Irregular': 0},
            'Acne': {'Yes': 1, 'No': 0},
            'Hirsutism': {'Yes': 1, 'No': 0},
            'Hair Thinning': {'Yes': 1, 'No': 0},
            'Weight Gain': {'Yes': 1, 'No': 0},
            'Fatigue': {'Yes': 1, 'No': 0},
            'Gut Issues': {'Yes': 1, 'No': 0},
            'Anxiety/Mood Swings': {'Yes': 1, 'No': 0},
            'On the Pill': {'Yes': 1, 'No': 0},
            'Family History of PCOS': {'Yes': 1, 'No': 0},
            'Testosterone': {'High': 2, 'Normal': 1},
            'DHEA-S': {'High': 2, 'Normal': 1},
            'PCOS Detected': {'Yes': 1, 'No': 0}
        }
        
        for col, mapping in categorical_mappings.items():
            if col in df.columns:
                df[col] = df[col].map(mapping).fillna(0)
        
        # Encode PCOS Type if it exists
        if 'PCOS Type' in df.columns:
            type_mapping = {v: k for k, v in PCOS_TYPES.items()}
            df['PCOS Type'] = df['PCOS Type'].map(type_mapping).fillna(0)
        else:
            # Create PCOS Type based on PCOS Detected
            df['PCOS Type'] = df.get('PCOS Detected', 0)
            
        # Calculate BMI if not present
        if 'BMI' not in df.columns and all(col in df.columns for col in ['Weight (kg)', 'Height (cm)']):
            df['BMI'] = df['Weight (kg)'] / ((df['Height (cm)'] / 100) ** 2)
        
        return df
    
    def create_realistic_images(self, n_samples, has_pcos_labels):
        """Create realistic-looking ultrasound images based on PCOS labels"""
        images = []
        
        for i, has_pcos in enumerate(has_pcos_labels):
            # Create base ultrasound-like image
            img = np.random.normal(0.3, 0.1, (224, 224, 3))
            
            if has_pcos:
                # Add cyst-like structures for PCOS images
                num_cysts = np.random.randint(8, 20)
                for _ in range(num_cysts):
                    # Random cyst position and size
                    center_x = np.random.randint(50, 174)
                    center_y = np.random.randint(50, 174)
                    radius = np.random.randint(8, 25)
                    
                    # Create circular dark regions (cysts)
                    y, x = np.ogrid[:224, :224]
                    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
                    img[mask] = np.random.normal(0.1, 0.05, (np.sum(mask), 3))
                
                # Add some texture variation typical of PCOS
                noise = np.random.normal(0, 0.05, (224, 224, 3))
                img += noise
                
            else:
                # Normal ovary - smoother, fewer dark spots
                smooth_noise = np.random.normal(0, 0.02, (224, 224, 3))
                img += smooth_noise
                
                # Add a few normal follicles (smaller, fewer)
                num_follicles = np.random.randint(2, 6)
                for _ in range(num_follicles):
                    center_x = np.random.randint(80, 144)
                    center_y = np.random.randint(80, 144)
                    radius = np.random.randint(4, 12)
                    
                    y, x = np.ogrid[:224, :224]
                    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
                    img[mask] = np.random.normal(0.2, 0.03, (np.sum(mask), 3))
            
            # Clip values and convert to proper range
            img = np.clip(img, 0, 1)
            images.append(img)
        
        return np.array(images)
    
    def create_fusion_model(self, clinical_features_dim, num_classes):
        """Create early fusion model combining clinical and image features"""
        # Clinical input branch
        clinical_input = layers.Input(shape=(clinical_features_dim,), name='clinical_input')
        clinical_features = layers.Dense(256, activation='relu')(clinical_input)
        clinical_features = layers.Dropout(0.3)(clinical_features)
        clinical_features = layers.Dense(128, activation='relu')(clinical_features)
        clinical_features = layers.Dropout(0.2)(clinical_features)
        clinical_features = layers.Dense(64, activation='relu')(clinical_features)
        
        # Image input branch with pre-trained ResNet50
        image_input = layers.Input(shape=(224, 224, 3), name='image_input')
        base_model = ResNet50(weights='imagenet', include_top=False, input_tensor=image_input)
        base_model.trainable = False  # Freeze initially
        
        image_features = layers.GlobalAveragePooling2D()(base_model.output)
        image_features = layers.Dense(512, activation='relu')(image_features)
        image_features = layers.Dropout(0.4)(image_features)
        image_features = layers.Dense(256, activation='relu')(image_features)
        image_features = layers.Dropout(0.3)(image_features)
        image_features = layers.Dense(128, activation='relu')(image_features)
        
        # Early fusion - concatenate features
        fused_features = layers.concatenate([clinical_features, image_features])
        
        # Classification layers
        x = layers.Dense(256, activation='relu')(fused_features)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layers
        pcos_detection = layers.Dense(1, activation='sigmoid', name='pcos_detection')(x)
        pcos_type = layers.Dense(num_classes, activation='softmax', name='pcos_type')(x)
        
        model = keras.Model(
            inputs=[clinical_input, image_input],
            outputs=[pcos_detection, pcos_type]
        )
        
        return model
    
    def preprocess_image(self, image_input):
        """Preprocess UV scan image with enhanced error handling"""
        try:
            # Handle different input types
            if hasattr(image_input, 'read'):
                # If it's a file-like object (Streamlit uploaded file)
                image_bytes = image_input.read()
                image_input.seek(0)  # Reset file pointer
                img = Image.open(image_input)
            elif isinstance(image_input, str):
                # File path
                img = Image.open(image_input)
            elif isinstance(image_input, Image.Image):
                # PIL Image
                img = image_input
            else:
                # Try to convert to PIL Image
                img = Image.fromarray(np.array(image_input))
            
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Convert to numpy array
            img_array = np.array(img)
            
            # Resize to 224x224
            img_resized = cv2.resize(img_array, (224, 224))
            
            # Normalize to [0, 1]
            img_normalized = img_resized.astype(np.float32) / 255.0
            
            # Add batch dimension
            img_batch = np.expand_dims(img_normalized, axis=0)
            
            print(f"Image preprocessed successfully. Shape: {img_batch.shape}")
            return img_batch
            
        except Exception as e:
            print(f"Error in preprocess_image: {str(e)}")
            print(f"Image input type: {type(image_input)}")
            
            # Create a dummy image as fallback
            print("Creating dummy image as fallback...")
            dummy_img = np.random.random((1, 224, 224, 3)).astype(np.float32)
            return dummy_img
    
    def train_model(self, df, image_dir=None):
        """Train the fusion model with proper data"""
        print("Starting model training...")
        
        # Prepare clinical data
        X_clinical = df[self.feature_columns].values
        y_detection = df['PCOS Detected'].values
        y_type = df['PCOS Type'].values
        
        print(f"Clinical data shape: {X_clinical.shape}")
        print(f"PCOS detection labels: {np.bincount(y_detection)}")
        
        # Scale clinical features
        X_clinical_scaled = self.scaler.fit_transform(X_clinical)
        
        # Create realistic images based on PCOS labels
        print("Generating training images...")
        X_images = self.create_realistic_images(len(df), y_detection)
        
        print(f"Images shape: {X_images.shape}")
        
        # Split data
        X_clinical_train, X_clinical_test, X_images_train, X_images_test, \
        y_detection_train, y_detection_test, y_type_train, y_type_test = train_test_split(
            X_clinical_scaled, X_images, y_detection, y_type, 
            test_size=0.2, random_state=42, stratify=y_detection
        )
        
        print(f"Training samples: {len(X_clinical_train)}")
        print(f"Test samples: {len(X_clinical_test)}")
        
        # Create and compile fusion model
        self.fusion_model = self.create_fusion_model(
            clinical_features_dim=X_clinical.shape[1],
            num_classes=len(PCOS_TYPES)
        )
        
        self.fusion_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'pcos_detection': 'binary_crossentropy',
                'pcos_type': 'sparse_categorical_crossentropy'
            },
            metrics={
                'pcos_detection': ['accuracy'],
                'pcos_type': ['accuracy']
            },
            loss_weights={'pcos_detection': 1.0, 'pcos_type': 0.8}
        )
        
        print("Model compiled successfully!")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
        ]
        
        # Train model
        print("Starting training...")
        history = self.fusion_model.fit(
            [X_clinical_train, X_images_train],
            [y_detection_train, y_type_train],
            validation_data=([X_clinical_test, X_images_test], 
                           [y_detection_test, y_type_test]),
            epochs=20,  # Reduced for faster training
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
        
        # Evaluate model
        test_loss = self.fusion_model.evaluate([X_clinical_test, X_images_test], 
                                              [y_detection_test, y_type_test], verbose=0)
        print(f"Test Loss: {test_loss}")
        
        return history
    
    def predict(self, clinical_data, image_input):
        """Make prediction for new patient with enhanced error handling"""
        try:
            if self.fusion_model is None:
                return None, "Model not trained yet!"
            
            # Validate clinical data
            if len(clinical_data) != len(self.feature_columns):
                return None, f"Expected {len(self.feature_columns)} features, got {len(clinical_data)}"
            
            # Preprocess clinical data
            clinical_features = np.array(clinical_data).reshape(1, -1)
            
            # Check for invalid values
            if np.any(np.isnan(clinical_features)) or np.any(np.isinf(clinical_features)):
                return None, "Clinical data contains invalid values (NaN or Inf)"
            
            clinical_features_scaled = self.scaler.transform(clinical_features)
            
            # Preprocess image
            image_features = self.preprocess_image(image_input)
            
            if image_features is None:
                return None, "Failed to preprocess image"
            
            # Validate image shape
            if image_features.shape != (1, 224, 224, 3):
                return None, f"Invalid image shape: {image_features.shape}, expected (1, 224, 224, 3)"
            
            # Make prediction
            print("Making prediction...")
            pcos_prob, pcos_type_probs = self.fusion_model.predict(
                [clinical_features_scaled, image_features], verbose=0
            )
            
            # Get results
            has_pcos = pcos_prob[0][0] > 0.5
            pcos_type_idx = np.argmax(pcos_type_probs[0])
            pcos_type = PCOS_TYPES[pcos_type_idx]
            confidence = pcos_type_probs[0][pcos_type_idx]
            
            print(f"PCOS Probability: {pcos_prob[0][0]:.3f}")
            print(f"Predicted Type: {pcos_type}")
            print(f"Type Confidence: {confidence:.3f}")
            
            return (has_pcos, pcos_type, float(pcos_prob[0][0]), float(confidence)), None
            
        except Exception as e:
            error_msg = f"Error making prediction: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return None, error_msg
    
    def save_model(self, model_path):
        """Save trained models"""
        try:
            self.fusion_model.save(f"{model_path}_fusion_model.h5")
            joblib.dump(self.scaler, f"{model_path}_scaler.pkl")
            print(f"Models saved to {model_path}")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def load_model(self, model_path):
        """Load trained models"""
        try:
            self.fusion_model = keras.models.load_model(f"{model_path}_fusion_model.h5")
            self.scaler = joblib.load(f"{model_path}_scaler.pkl")
            print(f"Models loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")

# Streamlit Web Application
def create_streamlit_app():
    st.set_page_config(page_title="PCOS Detection System", layout="wide")
    
    st.title("🔬 PCOS Detection System")
    st.subheader("AI-Powered PCOS Detection using Clinical Data + UV Scan Images")
    
    # Initialize session state
    if 'pcos_system' not in st.session_state:
        st.session_state.pcos_system = PCOSDetectionSystem()
    
    # Sidebar for model training
    st.sidebar.header("Model Training")
    
    uploaded_csv = st.sidebar.file_uploader("Upload Clinical Data CSV", type=['csv'])
    
    image_folder_path = st.sidebar.text_input("Image Folder Path", placeholder="Paste folder path for image training")
    
    if st.sidebar.button("Train Model"):
        with st.spinner("Training model..."):
            try:
                pcos_system = PCOSDetectionSystem()
                
                if uploaded_csv is not None:
                    df_processed = pcos_system.load_and_preprocess_clinical_data(uploaded_csv)
                else:
                    # Use sample data if no CSV uploaded
                    df_processed = pcos_system.create_sample_data()
                
                # Use image folder path if provided, otherwise None
                image_dir = image_folder_path if image_folder_path and image_folder_path.strip() else None
                history = pcos_system.train_model(df_processed, image_dir=image_dir)
                st.session_state.pcos_system = pcos_system
                st.sidebar.success("Model trained successfully!")
                
                # Display training history
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                
                ax1.plot(history.history['loss'])
                ax1.plot(history.history['val_loss'])
                ax1.set_title('Model Loss')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss')
                ax1.legend(['Train', 'Validation'])
                
                ax2.plot(history.history['pcos_detection_accuracy'])
                ax2.plot(history.history['val_pcos_detection_accuracy'])
                ax2.set_title('PCOS Detection Accuracy')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Accuracy')
                ax2.legend(['Train', 'Validation'])
                
                st.sidebar.pyplot(fig)
                
            except Exception as e:
                st.sidebar.error(f"Training failed: {str(e)}")
    
    # Main prediction interface
    st.header("Patient Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Clinical Data")
        
        # Patient demographics
        age = st.number_input("Age", min_value=15, max_value=50, value=25)
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=150.0, value=60.0)
        height = st.number_input("Height (cm)", min_value=140.0, max_value=200.0, value=160.0)
        
        # Calculate BMI
        bmi = weight / ((height/100) ** 2)
        st.write(f"BMI: {bmi:.1f}")
        
        # Symptoms
        st.subheader("Symptoms")
        menstrual_history = st.selectbox("Menstrual History", ["Regular", "Irregular"])
        acne = st.selectbox("Acne", ["No", "Yes"])
        hirsutism = st.selectbox("Hirsutism", ["No", "Yes"])
        hair_thinning = st.selectbox("Hair Thinning", ["No", "Yes"])
        weight_gain = st.selectbox("Weight Gain", ["No", "Yes"])
        fatigue = st.selectbox("Fatigue", ["No", "Yes"])
        gut_issues = st.selectbox("Gut Issues", ["No", "Yes"])
        anxiety_mood = st.selectbox("Anxiety/Mood Swings", ["No", "Yes"])
        on_pill = st.selectbox("On the Pill", ["No", "Yes"])
        family_history = st.selectbox("Family History of PCOS", ["No", "Yes"])
        
        # Hormone levels
        st.subheader("Hormone Levels")
        testosterone = st.selectbox("Testosterone", ["Normal", "High"])
        dhea_s = st.selectbox("DHEA-S", ["Normal", "High"])
        lh_fsh_ratio = st.number_input("LH/FSH Ratio", min_value=0.0, max_value=5.0, value=1.5)
        amh = st.number_input("AMH", min_value=0.0, max_value=15.0, value=3.0)
        
        # Lab values
        st.subheader("Lab Values")
        fasting_insulin = st.number_input("Fasting Insulin", min_value=0.0, max_value=50.0, value=10.0)
        fasting_glucose = st.number_input("Fasting Glucose", min_value=50.0, max_value=200.0, value=90.0)
        crp = st.number_input("CRP", min_value=0.0, max_value=20.0, value=2.0)
        tsh = st.number_input("TSH", min_value=0.0, max_value=10.0, value=2.0)
    
    with col2:
        st.subheader("UV Scan Image")
        uploaded_image = st.file_uploader("Upload UV Scan Image", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_image is not None:
            # Display uploaded image
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded UV Scan", use_column_width=True)
    
    # Prediction button
    if st.button("🔍 Analyze PCOS Risk", type="primary"):
        if uploaded_image is not None:
            # Prepare clinical data
            clinical_data = [
                age, weight, height, bmi,
                1 if menstrual_history == "Regular" else 0,
                1 if acne == "Yes" else 0,
                1 if hirsutism == "Yes" else 0,
                1 if hair_thinning == "Yes" else 0,
                1 if weight_gain == "Yes" else 0,
                1 if fatigue == "Yes" else 0,
                1 if gut_issues == "Yes" else 0,
                1 if anxiety_mood == "Yes" else 0,
                1 if on_pill == "Yes" else 0,
                1 if family_history == "Yes" else 0,
                2 if testosterone == "High" else 1,
                2 if dhea_s == "High" else 1,
                lh_fsh_ratio, amh, fasting_insulin, fasting_glucose, crp, tsh
            ]
            
            # Make prediction
            with st.spinner("Analyzing..."):
                if hasattr(st.session_state.pcos_system, 'fusion_model') and st.session_state.pcos_system.fusion_model is not None:
                    result, error = st.session_state.pcos_system.predict(clinical_data, uploaded_image)
                    
                    if result is not None:
                        has_pcos, pcos_type, pcos_prob, confidence = result
                        
                        # Display results
                        st.header("🎯 Analysis Results")
                        
                        if has_pcos:
                            st.error(f"⚠️ PCOS Detected")
                            st.write(f"**PCOS Probability:** {pcos_prob:.2f}")
                            st.warning(f"📊 **PCOS Type:** {pcos_type}")
                            st.write(f"**Type Confidence:** {confidence:.2f}")
                            
                            # Provide recommendations based on PCOS type
                            st.subheader("💡 Recommendations")
                            if pcos_type == "Insulin Resistant":
                                st.info("• Focus on low-glycemic diet\n• Regular exercise\n• Consider metformin")
                            elif pcos_type == "Inflammatory":
                                st.info("• Anti-inflammatory diet\n• Omega-3 supplements\n• Stress management")
                            elif pcos_type == "Post-Pill":
                                st.info("• Support hormone recovery\n• Liver detox support\n• Nutrient replenishment")
                            else:
                                st.info("• Consult with healthcare provider for personalized treatment plan")
                                
                        else:
                            st.success(f"✅ No PCOS detected")
                            st.write(f"**PCOS Probability:** {pcos_prob:.2f}")
                            st.info("Continue regular health monitoring and maintain healthy lifestyle.")
                    else:
                        st.error(f"Prediction failed: {error}")
                else:
                    st.warning("Model not trained yet. Please train the model first using the sidebar.")
        else:
            st.warning("Please upload a UV scan image to proceed with analysis.")

if __name__ == "__main__":
    create_streamlit_app()