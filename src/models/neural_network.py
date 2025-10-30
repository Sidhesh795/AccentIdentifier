"""
Neural network model for accent classification
"""
import os
import numpy as np
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.utils.logger import setup_logger
from src.models.model_config import ModelConfig
from sklearn.preprocessing import LabelEncoder

logger = setup_logger(__name__)

class AccentClassifierNN:
    """Neural Network for Accent Classification"""
    
    def __init__(self, config):
        """
        Initialize classifier
        
        Args:
            config: Configuration dictionary
        """
        self.config = ModelConfig(config)
        self.model = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.history = None
        
        logger.info("Initialized AccentClassifierNN")
        logger.info(str(self.config))
    
    def load_data(self, features_dir):
        """Load and preprocess features"""
        logger.info("Loading features...")
        
        X = np.load(Path(features_dir) / 'X_features.npy')
        y = np.load(Path(features_dir) / 'y_labels.npy')
        
        # Clean labels
        def clean_label(label):
            label = str(label).strip()
            if ',' in label:
                label = label.split(',')[0].strip()
            return ' '.join(label.split())
        
        y = np.array([clean_label(label) for label in y])
        unique_labels = np.unique(y)
        
        logger.info(f"Unique accent labels: {unique_labels.tolist()}")
        logger.info(f"Loaded {len(X)} samples with {X.shape[1]} features")
        logger.info(f"Number of classes: {len(unique_labels)}")
        
        return X, y
    
    def prepare_data(self, X, y):
        """Prepare data for training"""
        logger.info("Preparing data...")
        
        # Encode labels first
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y_encoded,
            test_size=self.config.test_size + self.config.val_size,
            random_state=42,
            stratify=y_encoded
        )
        
        # Apply augmentation
        X_train_aug, y_train_aug = self.add_augmentation(X_train, y_train)
        
        # Reshape for scaling
        orig_shape = X_train_aug.shape
        X_train_2d = X_train_aug.reshape(len(X_train_aug), -1)
        X_temp_2d = X_temp.reshape(len(X_temp), -1)
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_2d = self.scaler.fit_transform(X_train_2d)
        X_temp_2d = self.scaler.transform(X_temp_2d)
        
        # Split validation and test
        val_ratio = self.config.val_size / (self.config.test_size + self.config.val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp_2d, y_temp,
            test_size=0.5,
            random_state=42,
            stratify=y_temp
        )
        
        # Reshape back to 3D
        X_train = X_train_2d.reshape(-1, orig_shape[1], orig_shape[2])
        X_val = X_val.reshape(-1, orig_shape[1], orig_shape[2])
        X_test = X_test.reshape(-1, orig_shape[1], orig_shape[2])
        
        # Compute class weights from augmented training labels
        self.n_classes = len(self.label_encoder.classes_)
        classes = np.arange(self.n_classes)
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train_aug)
        self.class_weight = {int(i): float(w) for i, w in enumerate(weights)}
        logger.info(f"Computed class weights: {self.class_weight}")

        # Convert to one-hot encoding
        y_train = tf.keras.utils.to_categorical(y_train_aug, self.n_classes)
        y_val = tf.keras.utils.to_categorical(y_val, self.n_classes)
        y_test = tf.keras.utils.to_categorical(y_test, self.n_classes)
        
        # Save test data
        test_data_dir = Path('data/features')
        test_data_dir.mkdir(parents=True, exist_ok=True)
        
        np.save(test_data_dir / 'X_test.npy', X_test)
        np.save(test_data_dir / 'y_test.npy', y_test)
        np.save(test_data_dir / 'label_encoder_classes.npy', self.label_encoder.classes_)
        
        logger.info(f"Training set shape: {X_train.shape}")
        logger.info(f"Validation set shape: {X_val.shape}")
        logger.info(f"Test set shape: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_model(self, input_shape, num_classes):
        """Build high-accuracy neural network architecture"""
        # Enable mixed precision and XLA
        mixed_precision.set_global_policy('mixed_float16')
        try:
            tf.config.optimizer.set_jit(True)
        except Exception:
            pass

        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.Conv1D(32, kernel_size=5, strides=2, padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv1D(64, kernel_size=3, padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.GlobalAveragePooling1D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.25),
            layers.Dense(num_classes, activation='softmax', dtype='float32')  # ensure float32 logits
        ])

        # use label smoothing to improve generalization
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.08)

        optimizer = keras.optimizers.AdamW(
            learning_rate=self.config.learning_rate,
            weight_decay=0.0005
        )

        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )
        logger.info("Built lightweight model")
        return model
    
    def get_callbacks(self):
        """Create training callbacks"""
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,           # Reduced patience
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=3,          # Reduced patience
                min_lr=1e-6,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath='models/checkpoints/model_epoch_{epoch:02d}_val_acc_{val_accuracy:.4f}.keras',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]
        return callback_list
    
    def train(self, X_train, y_train, X_val, y_val):
        """Train the neural network"""
        logger.info("Starting training...")
        
        # Convert to tf.data with cache/prefetch and larger batch
        batch = self.config.batch_size
        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_ds = train_ds.cache().shuffle(2048).batch(batch).prefetch(tf.data.AUTOTUNE)

        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_ds = val_ds.batch(batch).prefetch(tf.data.AUTOTUNE)

        self.model = self.build_model((X_train.shape[1], X_train.shape[2]), self.n_classes)

        # pass class_weight (if present) to fit to handle imbalance
        class_weight = getattr(self, 'class_weight', None)

        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            callbacks=self.get_callbacks(),
            class_weight=class_weight,
            verbose=1
        )
        
        logger.info("Training complete!")
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            test_loss, test_accuracy
        """
        logger.info("Evaluating model on test set...")
        
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        logger.info(f"\nTest Results:")
        logger.info(f"  Loss:     {test_loss:.4f}")
        logger.info(f"  Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Args:
            X: Input features
            
        Returns:
            Predicted probabilities for each class
        """
        # Reshape and scale if needed
        if hasattr(self, 'scaler'):
            X_2d = X.reshape(len(X), -1)
            X_2d = self.scaler.transform(X_2d)
            X = X_2d.reshape(X.shape)
        
        # Get predicted probabilities
        y_pred = self.model.predict(X)
        return y_pred
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X: Input features
            
        Returns:
            Class probabilities
        """
        return self.model.predict(X, verbose=0)
    
    def save_model(self, output_dir):
        """
        Save model and preprocessors
        
        Args:
            output_dir: Directory to save model
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model
        model_path = Path(output_dir) / 'accent_classifier_nn.keras'
        self.model.save(model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save preprocessors
        joblib.dump(self.label_encoder, Path(output_dir) / 'label_encoder.pkl')
        joblib.dump(self.scaler, Path(output_dir) / 'scaler.pkl')
        logger.info(f"Preprocessors saved to {output_dir}")
        
        # Save class names
        with open(Path(output_dir) / 'class_names.txt', 'w') as f:
            for name in self.label_encoder.classes_:
                f.write(f"{name}\n")
    
    def load_model(self, model_dir):
        """
        Load saved model and preprocessors
        
        Args:
            model_dir: Directory containing saved model
        """
        logger.info(f"Loading model from {model_dir}")
        
        self.model = keras.models.load_model(Path(model_dir) / 'accent_classifier_nn.keras')
        self.label_encoder = joblib.load(Path(model_dir) / 'label_encoder.pkl')
        self.scaler = joblib.load(Path(model_dir) / 'scaler.pkl')
        
        logger.info("Model loaded successfully!")
    
    def add_augmentation(self, X, y):
        """Apply data augmentation"""
        logger.info("Applying data augmentation...")
        
        X = tf.convert_to_tensor(X, dtype=tf.float32)
        
        def add_noise(x):
            noise = tf.random.normal(shape=tf.shape(x), mean=0.0, stddev=0.002)
            return x + noise
        
        def time_shift(x):
            shift = tf.random.uniform(shape=[], minval=-10, maxval=10, dtype=tf.int32)
            return tf.roll(x, shift=shift, axis=0)
        
        def pitch_shift(x):
            scale = tf.random.uniform(shape=[], minval=0.95, maxval=1.05)
            return x * scale
        
        # Create augmented data
        X_noise = tf.map_fn(add_noise, X)
        X_shift = tf.map_fn(time_shift, X)
        X_pitch = tf.map_fn(pitch_shift, X)
        
        # Combine original and augmented data
        X_aug = tf.concat([X, X_noise, X_shift, X_pitch], axis=0)
        y_aug = np.tile(y, 4)
        
        logger.info(f"Data size after augmentation: {X_aug.shape[0]} samples")
        return X_aug.numpy(), y_aug