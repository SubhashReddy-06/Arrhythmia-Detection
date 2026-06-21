# Configuration file for Arrhythmia Detection System

import os
from datetime import datetime

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
FRONTEND_DIR = os.path.join(PROJECT_ROOT, 'frontend')

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Model Configuration
MODEL_CONFIG = {
    'input_shape': (5000, 12),  # (sequence_length, num_leads)
    'num_classes': 5,
    'sequence_length': 5000,
    'num_leads': 12,
    'model_type': 'full',  # 'full' or 'simplified'
}

# Training Configuration
TRAINING_CONFIG = {
    'epochs': 50,
    'batch_size': 32,
    'learning_rate': 0.001,
    'validation_split': 0.2,
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
    'reduce_lr_factor': 0.5,
}

# Data Configuration
DATA_CONFIG = {
    'num_samples': 2000,
    'sequence_length': 5000,
    'num_leads': 12,
    'test_split': 0.2,
    'val_split': 0.1,
    'random_state': 42,
}

# Flask Configuration
FLASK_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'threaded': True,
}

# API Configuration
API_CONFIG = {
    'max_batch_size': 100,
    'timeout': 30,
    'request_limit': 1000,  # requests per minute
}

# Preprocessing Configuration
PREPROCESSING_CONFIG = {
    'normalize': True,
    'scaler_type': 'standard',  # 'standard' or 'minmax'
    'pad_value': 0,
    'pad_mode': 'constant',
}

# Arrhythmia Classes
ARRHYTHMIA_CLASSES = {
    0: {
        'name': 'Normal Sinus Rhythm (N)',
        'code': 'NSR',
        'description': 'Normal heart rhythm',
        'severity': 'Low',
    },
    1: {
        'name': 'Atrial Fibrillation (AF)',
        'code': 'AFib',
        'description': 'Irregular atrial contractions',
        'severity': 'Medium',
    },
    2: {
        'name': 'Supraventricular Tachycardia (SVT)',
        'code': 'SVT',
        'description': 'Fast rhythm above ventricles',
        'severity': 'Medium',
    },
    3: {
        'name': 'Ventricular Tachycardia (VT)',
        'code': 'VT',
        'description': 'Fast, life-threatening rhythm',
        'severity': 'High',
    },
    4: {
        'name': 'Bradycardia (BR)',
        'code': 'Brad',
        'description': 'Abnormally slow heart rate',
        'severity': 'Low-Medium',
    },
}

# Model Paths
MODEL_PATHS = {
    'main_model': os.path.join(MODELS_DIR, 'arrhythmia_model.h5'),
    'best_model': os.path.join(MODELS_DIR, 'best_model.h5'),
    'training_history': os.path.join(MODELS_DIR, 'training_history.json'),
    'training_plot': os.path.join(MODELS_DIR, 'training_history.png'),
}

# Logging Configuration
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
        'detailed': {
            'format': '%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d - %(funcName)s(): %(message)s'
        },
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
        'file': {
            'level': 'DEBUG',
            'formatter': 'detailed',
            'class': 'logging.FileHandler',
            'filename': os.path.join(PROJECT_ROOT, 'app.log'),
        },
    },
    'loggers': {
        '': {
            'handlers': ['default', 'file'],
            'level': 'DEBUG',
            'propagate': True
        }
    }
}

# Confidence Thresholds
CONFIDENCE_THRESHOLDS = {
    'high': 0.9,      # > 90% confidence
    'medium': 0.7,    # 70-90% confidence
    'low': 0.5,       # 50-70% confidence
}

# System Configuration
SYSTEM_CONFIG = {
    'version': '1.0.0',
    'created': '2024-04-22',
    'author': 'Arrhythmia Detection Team',
    'use_gpu': True,  # Enable GPU if available
    'gpu_memory_fraction': 0.8,
}

def get_config(key, default=None):
    """Get configuration value by key"""
    configs = {
        'MODEL': MODEL_CONFIG,
        'TRAINING': TRAINING_CONFIG,
        'DATA': DATA_CONFIG,
        'FLASK': FLASK_CONFIG,
        'API': API_CONFIG,
        'PREPROCESSING': PREPROCESSING_CONFIG,
        'CLASSES': ARRHYTHMIA_CLASSES,
        'PATHS': MODEL_PATHS,
        'THRESHOLDS': CONFIDENCE_THRESHOLDS,
        'SYSTEM': SYSTEM_CONFIG,
    }
    
    if '.' in key:
        parts = key.split('.')
        config = configs.get(parts[0], {})
        for part in parts[1:]:
            config = config.get(part, {})
        return config if config else default
    
    return configs.get(key, default)


if __name__ == '__main__':
    print("Configuration loaded successfully!")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Models Directory: {MODELS_DIR}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"Input Shape: {MODEL_CONFIG['input_shape']}")
    print(f"Number of Classes: {MODEL_CONFIG['num_classes']}")
