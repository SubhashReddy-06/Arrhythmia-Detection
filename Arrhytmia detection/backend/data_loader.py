"""
Data Loader Module - Load real ECG data from various sources

This module provides utilities to load ECG data from:
- CSV files
- JSON files
- Excel files
- Raw numpy arrays
- Medical database formats
"""

import os
import numpy as np
import pandas as pd
import json
from typing import Tuple, List, Optional
import warnings

warnings.filterwarnings('ignore')


class ECGDataLoader:
    """Load and parse ECG data from various formats"""
    
    def __init__(self, num_leads=12, target_length=5000):
        """
        Initialize data loader
        
        Args:
            num_leads: Number of ECG leads (default: 12)
            target_length: Target sequence length (default: 5000)
        """
        self.num_leads = num_leads
        self.target_length = target_length
    
    def load_csv(self, filepath: str, label_column: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Load ECG data from CSV file
        
        Expected format:
        - First 12 columns: 12 leads of ECG data
        - Optional last column: label/diagnosis
        
        Args:
            filepath: Path to CSV file
            label_column: Name of label column (auto-detect if None)
        
        Returns:
            X: Array of shape (n_samples, sequence_length, n_leads)
            y: Array of labels (or None if not present)
        """
        df = pd.read_csv(filepath)
        
        # Identify lead columns
        lead_columns = [col for col in df.columns if 'lead' in col.lower()][:self.num_leads]
        
        if len(lead_columns) < self.num_leads:
            # Assume first 12 numeric columns are leads
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:self.num_leads]
            lead_columns = numeric_cols
        
        # Extract lead data
        X = df[lead_columns].values
        
        # Extract labels if present
        y = None
        if label_column and label_column in df.columns:
            y = df[label_column].values
        elif 'label' in df.columns:
            y = df['label'].values
        elif 'diagnosis' in df.columns:
            y = df['diagnosis'].values
        
        # Reshape if needed
        if len(X.shape) == 2:
            X = self._reshape_to_3d(X)
        
        return X, y
    
    def load_json(self, filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Load ECG data from JSON file
        
        Expected format:
        {
            "ecg_data": [[...], [...], ..., [...]],  // Array of 12 leads
            "label": 0  // Optional
        }
        
        Or array of above objects for multiple samples
        
        Args:
            filepath: Path to JSON file
        
        Returns:
            X: Array of shape (n_samples, sequence_length, n_leads)
            y: Array of labels (or None if not present)
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        X_list = []
        y_list = []
        
        # Handle single sample or array of samples
        if not isinstance(data, list):
            data = [data]
        
        for sample in data:
            if 'ecg_data' in sample:
                ecg = np.array(sample['ecg_data'], dtype=np.float32)
                X_list.append(ecg)
                
                if 'label' in sample:
                    y_list.append(sample['label'])
        
        X = np.array(X_list)
        
        # Reshape if needed
        if len(X.shape) == 2:
            X = self._reshape_to_3d(X)
        
        y = np.array(y_list) if y_list else None
        
        return X, y
    
    def load_excel(self, filepath: str, label_column: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Load ECG data from Excel file"""
        df = pd.read_excel(filepath)
        return self.load_csv_dataframe(df, label_column)
    
    def load_csv_dataframe(self, df: pd.DataFrame, label_column: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Load from pandas DataFrame"""
        lead_columns = [col for col in df.columns if 'lead' in col.lower()][:self.num_leads]
        
        if len(lead_columns) < self.num_leads:
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:self.num_leads]
            lead_columns = numeric_cols
        
        X = df[lead_columns].values
        
        y = None
        if label_column and label_column in df.columns:
            y = df[label_column].values
        elif 'label' in df.columns:
            y = df['label'].values
        
        if len(X.shape) == 2:
            X = self._reshape_to_3d(X)
        
        return X, y
    
    def _reshape_to_3d(self, X: np.ndarray) -> np.ndarray:
        """
        Reshape 2D array to 3D if needed
        
        If X is (n_samples, n_leads), reshape to (n_samples, target_length, n_leads)
        Each lead value is repeated to reach target_length
        """
        if len(X.shape) == 2 and X.shape[1] == self.num_leads:
            n_samples = X.shape[0]
            X_3d = np.zeros((n_samples, self.target_length, self.num_leads))
            for i in range(n_samples):
                for j in range(self.num_leads):
                    X_3d[i, :, j] = np.repeat(X[i, j], self.target_length)
            return X_3d
        elif len(X.shape) == 2:
            # Transpose if (n_leads, sequence_length)
            if X.shape[0] == self.num_leads:
                return np.transpose(X, (1, 0))
        
        return X
    
    def load_physionet(self, record_name: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Load ECG data from PhysioNet database
        
        Requires: wfdb library
        
        Args:
            record_name: Name of PhysioNet record (e.g., 'mitdb/100')
        
        Returns:
            X: ECG data
            y: Annotations (if available)
        """
        try:
            import wfdb
        except ImportError:
            print("Install wfdb: pip install wfdb")
            return None, None
        
        record = wfdb.rdrecord(record_name, channels=list(range(self.num_leads)))
        X = record.p_signal[:, :self.num_leads]
        
        # Normalize to target length
        if X.shape[0] != self.target_length:
            X = self._resample_signal(X)
        
        return X[np.newaxis, :, :], None  # Return as (1, length, leads)
    
    def _resample_signal(self, signal: np.ndarray) -> np.ndarray:
        """Resample signal to target length"""
        from scipy.signal import resample
        
        resampled = np.zeros((self.target_length, signal.shape[1]))
        for i in range(signal.shape[1]):
            resampled[:, i] = resample(signal[:, i], self.target_length)
        
        return resampled
    
    @staticmethod
    def validate_data(X: np.ndarray, y: Optional[np.ndarray] = None) -> bool:
        """
        Validate ECG data
        
        Args:
            X: Input data
            y: Labels (optional)
        
        Returns:
            True if valid, raises exception if invalid
        """
        if X is None:
            raise ValueError("X cannot be None")
        
        if len(X.shape) != 3:
            raise ValueError(f"X must be 3D (n_samples, sequence_length, n_leads), got {X.shape}")
        
        if X.shape[2] != 12:
            raise ValueError(f"Expected 12 leads, got {X.shape[2]}")
        
        if X.shape[1] < 1000:
            raise ValueError(f"Sequence too short: {X.shape[1]} < 1000")
        
        if y is not None:
            if len(y) != X.shape[0]:
                raise ValueError(f"y length {len(y)} != X length {X.shape[0]}")
        
        return True


# Convenience functions
def load_ecg_data(filepath: str, format: str = None, **kwargs) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Load ECG data from file (auto-detect format if not specified)
    
    Args:
        filepath: Path to data file
        format: 'csv', 'json', 'excel' (auto-detected if None)
        **kwargs: Additional arguments for loader
    
    Returns:
        X: ECG data
        y: Labels or None
    """
    loader = ECGDataLoader(**kwargs)
    
    # Auto-detect format
    if format is None:
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.csv':
            format = 'csv'
        elif ext == '.json':
            format = 'json'
        elif ext in ['.xlsx', '.xls']:
            format = 'excel'
        else:
            raise ValueError(f"Unknown format: {ext}")
    
    if format == 'csv':
        return loader.load_csv(filepath, **kwargs)
    elif format == 'json':
        return loader.load_json(filepath)
    elif format == 'excel':
        return loader.load_excel(filepath, **kwargs)
    else:
        raise ValueError(f"Unknown format: {format}")


# Example usage
if __name__ == '__main__':
    print("ECG Data Loader Module")
    print("=" * 50)
    
    # Example: Load from CSV
    # X, y = load_ecg_data('data/ecg_data.csv', format='csv')
    # print(f"Loaded data shape: {X.shape}")
    # print(f"Labels shape: {y.shape if y is not None else 'No labels'}")
    
    # Example: Load from JSON
    # X, y = load_ecg_data('data/ecg_data.json', format='json')
    
    # Example: Validate data
    # ECGDataLoader.validate_data(X, y)
    # print("Data validation passed!")
    
    print("\nAvailable functions:")
    print("- load_ecg_data(filepath, format)")
    print("- ECGDataLoader.load_csv(filepath)")
    print("- ECGDataLoader.load_json(filepath)")
    print("- ECGDataLoader.load_excel(filepath)")
    print("- ECGDataLoader.validate_data(X, y)")
