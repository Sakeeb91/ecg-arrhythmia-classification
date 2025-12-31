# Implementation Plan: ECG Arrhythmia Classification System

## Expert Role: ML/Biomedical Signal Processing Engineer

This role is optimal because:
- Medical signal processing requires domain-specific knowledge of ECG waveform morphology
- Healthcare ML demands explainability and clinical validation considerations
- Biomedical data has unique preprocessing requirements (filtering, artifact removal)
- Understanding of AAMI standards and clinical relevance of metrics is essential

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ECG Arrhythmia Classification System                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                      │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │   MIT-BIH DB    │    │   Data Loader   │    │  Patient Split  │         │
│  │   (PhysioNet)   │───▶│   (wfdb lib)    │───▶│   (Inter/Intra) │         │
│  │   48 records    │    │                 │    │                 │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PREPROCESSING LAYER                                  │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  Bandpass Filter│    │ Baseline Wander │    │   R-Peak        │         │
│  │  (0.5-40 Hz)    │───▶│    Removal      │───▶│   Detection     │         │
│  │  Butterworth    │    │  Median Filter  │    │  Pan-Tompkins   │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
│                                                          │                  │
│                                      ┌───────────────────┘                  │
│                                      ▼                                      │
│                         ┌─────────────────┐    ┌─────────────────┐         │
│                         │ Beat Segmentation│    │  Normalization  │         │
│                         │  ±180 samples   │───▶│   Z-score       │         │
│                         │  around R-peak  │    │                 │         │
│                         └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                          ┌───────────┴───────────┐
                          ▼                       ▼
┌─────────────────────────────────┐   ┌─────────────────────────────────────┐
│     CLASSICAL ML PIPELINE       │   │        DEEP LEARNING PIPELINE       │
│  ┌─────────────────┐           │   │   ┌─────────────────┐               │
│  │ Feature Extract │           │   │   │   Raw Beat      │               │
│  │ - Time Domain   │           │   │   │   (360, 1)      │               │
│  │ - Frequency     │           │   │   └────────┬────────┘               │
│  │ - Wavelet       │           │   │            │                         │
│  └────────┬────────┘           │   │            ▼                         │
│           │                    │   │   ┌─────────────────┐               │
│           ▼                    │   │   │    1D CNN       │               │
│  ┌─────────────────┐           │   │   │  or LSTM+Attn   │               │
│  │  StandardScaler │           │   │   └────────┬────────┘               │
│  └────────┬────────┘           │   │            │                         │
│           │                    │   │            ▼                         │
│           ▼                    │   │   ┌─────────────────┐               │
│  ┌─────────────────┐           │   │   │   Softmax (5)   │               │
│  │ RF / XGB / SVM  │           │   │   │   N,S,V,F,Q     │               │
│  └────────┬────────┘           │   │   └────────┬────────┘               │
└───────────┼─────────────────────┘   └────────────┼───────────────────────┘
            │                                      │
            └──────────────┬───────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          EVALUATION LAYER                                    │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  Metrics        │    │  Confusion      │    │  ROC-AUC        │         │
│  │  P/R/F1/Acc     │    │  Matrix         │    │  (per class)    │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        EXPLAINABILITY LAYER                                  │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  SHAP Values    │    │   Grad-CAM      │    │   Attention     │         │
│  │  (Tree Models)  │    │   (CNN)         │    │   Weights       │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Technology Selection

| Component | Choice | Rationale | Fallback |
|-----------|--------|-----------|----------|
| Dataset Access | `wfdb` | Official PhysioNet library, well-documented | Manual download + scipy.io |
| Signal Processing | `scipy` + `neurokit2` | Comprehensive, free, excellent documentation | `biosppy` |
| Classical ML | `scikit-learn` + `xgboost` | Industry standard, free, extensive tutorials | LightGBM |
| Deep Learning | `PyTorch` | Flexible, great for learning, free | TensorFlow/Keras |
| Explainability | `shap` | Best-in-class for feature importance | LIME |
| Visualization | `matplotlib` + `seaborn` | Free, publication quality | Plotly |

---

## Phased Implementation Plan

### Phase 1: Data Foundation (Days 1-2)

**Scope:**
- Download MIT-BIH database using wfdb
- Implement data loader with patient-level splitting
- Create basic EDA notebook

**Deliverables:**
- `scripts/download_data.py`
- `src/data_loader.py`
- `notebooks/EDA.ipynb`

**Definition of Done:**
- [ ] All 48 records downloaded and verified
- [ ] Data loader returns (signal, annotations, patient_id) tuples
- [ ] EDA notebook shows class distribution, sample waveforms
- [ ] Inter-patient split implemented (DS1/DS2 paradigm)

**Technical Challenges:**
- Handling missing or corrupted records
- Understanding annotation symbol meanings
- Memory management for large files

**Code Skeleton:**
```python
# src/data_loader.py
import wfdb
import numpy as np
from typing import Tuple, List, Dict

class MITBIHLoader:
    """Load and manage MIT-BIH Arrhythmia Database."""

    AAMI_MAPPING = {
        'N': ['N', 'L', 'R', 'e', 'j'],
        'S': ['A', 'a', 'J', 'S'],
        'V': ['V', 'E'],
        'F': ['F'],
        'Q': ['/', 'f', 'Q']
    }

    DS1_RECORDS = [101, 106, 108, 109, 112, 114, 115, 116,
                   118, 119, 122, 124, 201, 203, 205, 207,
                   208, 209, 215, 220, 223, 230]
    DS2_RECORDS = [100, 103, 105, 111, 113, 117, 121, 123,
                   200, 202, 210, 212, 213, 214, 219, 221,
                   222, 228, 231, 232, 233, 234]

    def __init__(self, data_path: str = './data'):
        self.data_path = data_path

    def load_record(self, record_num: int) -> Tuple[np.ndarray, List]:
        """Load single record with signal and annotations."""
        # Implementation here
        pass

    def get_beats(self, record_num: int) -> List[Dict]:
        """Extract individual beats with labels."""
        # Implementation here
        pass
```

---

### Phase 2: Signal Processing Pipeline (Days 3-4)

**Scope:**
- Implement bandpass filtering (0.5-40 Hz)
- Implement baseline wander removal
- Implement R-peak detection
- Implement beat segmentation and normalization

**Deliverables:**
- `src/ecg_preprocessing.py`

**Definition of Done:**
- [ ] Bandpass filter removes noise without distorting QRS
- [ ] Baseline wander removal effective on test cases
- [ ] R-peak detection achieves >99% sensitivity on MIT-BIH
- [ ] Beat segmentation produces (360,) arrays centered on R-peak
- [ ] Unit tests for each preprocessing step

**Technical Challenges:**
- Choosing filter parameters to preserve clinically relevant features
- Handling edge cases (noisy segments, missed beats)
- Ensuring zero-phase filtering to avoid phase distortion

**Code Skeleton:**
```python
# src/ecg_preprocessing.py
import numpy as np
from scipy.signal import butter, filtfilt, medfilt
from typing import Tuple

class ECGPreprocessor:
    """ECG signal preprocessing pipeline."""

    def __init__(self, fs: int = 360):
        self.fs = fs

    def bandpass_filter(self, signal: np.ndarray,
                        lowcut: float = 0.5,
                        highcut: float = 40.0,
                        order: int = 4) -> np.ndarray:
        """Apply Butterworth bandpass filter."""
        nyq = 0.5 * self.fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, signal)

    def remove_baseline_wander(self, signal: np.ndarray,
                                kernel_size: int = 201) -> np.ndarray:
        """Remove baseline wander using median filter."""
        baseline = medfilt(signal, kernel_size)
        return signal - baseline

    def detect_r_peaks(self, signal: np.ndarray) -> np.ndarray:
        """Detect R-peaks using Pan-Tompkins algorithm."""
        # Implementation here
        pass

    def segment_beats(self, signal: np.ndarray,
                      r_peaks: np.ndarray,
                      before: int = 180,
                      after: int = 180) -> np.ndarray:
        """Segment beats around R-peaks."""
        # Implementation here
        pass
```

---

### Phase 3: Feature Engineering (Days 5-6)

**Scope:**
- Implement time-domain feature extraction
- Implement frequency-domain feature extraction
- Implement wavelet-based feature extraction
- Create feature extraction pipeline

**Deliverables:**
- `src/feature_extraction.py`

**Definition of Done:**
- [ ] 30-40 features extracted per beat
- [ ] Features normalized and validated
- [ ] Feature importance baseline established
- [ ] Documentation of each feature's clinical meaning

**Technical Challenges:**
- Understanding which features are clinically meaningful
- Handling edge cases (zero-division, NaN values)
- Balancing feature count vs. model complexity

**Code Skeleton:**
```python
# src/feature_extraction.py
import numpy as np
from scipy.stats import skew, kurtosis
from scipy.signal import welch
import pywt

class FeatureExtractor:
    """Extract features from ECG beats."""

    def __init__(self, fs: int = 360):
        self.fs = fs

    def time_domain_features(self, beat: np.ndarray) -> dict:
        """Extract time-domain statistical features."""
        return {
            'mean': np.mean(beat),
            'std': np.std(beat),
            'rms': np.sqrt(np.mean(beat**2)),
            'skewness': skew(beat),
            'kurtosis': kurtosis(beat),
            # ... more features
        }

    def frequency_domain_features(self, beat: np.ndarray) -> dict:
        """Extract frequency-domain features."""
        freqs, psd = welch(beat, fs=self.fs, nperseg=min(256, len(beat)))
        # Extract spectral features
        pass

    def wavelet_features(self, beat: np.ndarray,
                         wavelet: str = 'db4') -> dict:
        """Extract wavelet-based features."""
        coeffs = pywt.wavedec(beat, wavelet, level=4)
        # Extract coefficient statistics
        pass

    def extract_all(self, beat: np.ndarray) -> np.ndarray:
        """Extract all features as array."""
        pass
```

---

### Phase 4: Classical ML Models (Days 7-8)

**Scope:**
- Implement Random Forest classifier
- Implement XGBoost classifier
- Implement SVM classifier
- Create training pipeline with cross-validation

**Deliverables:**
- `src/models.py` (classical ML section)
- `src/train.py` (classical ML training)

**Definition of Done:**
- [ ] All three models train successfully
- [ ] 5-fold stratified cross-validation implemented
- [ ] Class weighting handles imbalance
- [ ] Model checkpointing saves best weights
- [ ] Training logs metrics per epoch/fold

**Technical Challenges:**
- Handling severe class imbalance (N >> V > S > F > Q)
- Avoiding overfitting with proper validation
- Hyperparameter tuning within compute constraints

**Code Skeleton:**
```python
# src/train.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import numpy as np

def train_classical_models(X: np.ndarray, y: np.ndarray):
    """Train and evaluate classical ML models."""

    models = {
        'RandomForest': RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            class_weight='balanced',
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=1  # Adjust for imbalance
        ),
        'SVM': SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            class_weight='balanced',
            probability=True
        )
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Training loop here
```

---

### Phase 5: Deep Learning Models (Days 9-11)

**Scope:**
- Implement 1D CNN architecture
- Implement LSTM with Attention
- Create PyTorch training loop
- Implement learning rate scheduling and early stopping

**Deliverables:**
- `src/models.py` (deep learning section)
- Updated `src/train.py`

**Definition of Done:**
- [ ] CNN trains and converges
- [ ] LSTM with attention trains and converges
- [ ] Training uses GPU if available
- [ ] Early stopping prevents overfitting
- [ ] Model achieves >95% accuracy on validation

**Technical Challenges:**
- Designing architecture for 1D signal data
- Implementing attention mechanism correctly
- Managing GPU memory on laptop
- Debugging gradient issues

**Code Skeleton:**
```python
# src/models.py
import torch
import torch.nn as nn

class CNN1D(nn.Module):
    """1D CNN for ECG classification."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            # ... more layers
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=-1)  # Global average pooling
        return self.classifier(x)


class LSTMAttention(nn.Module):
    """Bidirectional LSTM with Attention."""

    def __init__(self, input_size: int = 1,
                 hidden_size: int = 128,
                 num_classes: int = 5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, 1)
        lstm_out, _ = self.lstm(x)
        # Attention
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)
        return self.classifier(context)
```

---

### Phase 6: Evaluation & Explainability (Days 12-13)

**Scope:**
- Implement comprehensive evaluation metrics
- Create confusion matrix visualizations
- Implement SHAP for classical models
- Implement Grad-CAM for CNN

**Deliverables:**
- `src/evaluate.py`
- Visualization outputs

**Definition of Done:**
- [ ] Per-class precision, recall, F1 computed
- [ ] ROC curves generated for each class
- [ ] Confusion matrix visualized
- [ ] SHAP summary plot for feature importance
- [ ] Grad-CAM visualizations for sample predictions

**Code Skeleton:**
```python
# src/evaluate.py
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import shap

def evaluate_model(y_true, y_pred, y_proba, class_names):
    """Comprehensive model evaluation."""

    # Classification report
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names)

    # ROC-AUC
    plot_roc_curves(y_true, y_proba, class_names)

def explain_with_shap(model, X, feature_names):
    """Generate SHAP explanations."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values, X, feature_names=feature_names)
```

---

### Phase 7: Production Inference (Day 14)

**Scope:**
- Create production-ready inference class
- Add input validation
- Create demo script

**Deliverables:**
- `src/inference.py`
- `scripts/demo.py`

**Definition of Done:**
- [ ] Inference class loads saved model
- [ ] Processes raw ECG input end-to-end
- [ ] Returns predictions with confidence scores
- [ ] Demo script works with sample data
- [ ] Error handling for edge cases

**Code Skeleton:**
```python
# src/inference.py
import torch
import numpy as np
from typing import Dict, List

class ECGClassifier:
    """Production inference class for ECG classification."""

    CLASS_NAMES = ['Normal', 'Supraventricular', 'Ventricular',
                   'Fusion', 'Unknown']

    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = device
        self.model = self._load_model(model_path)
        self.preprocessor = ECGPreprocessor()

    def predict(self, ecg_signal: np.ndarray,
                fs: int = 360) -> List[Dict]:
        """Predict arrhythmia classes for ECG signal."""
        # Preprocess
        filtered = self.preprocessor.bandpass_filter(ecg_signal)
        r_peaks = self.preprocessor.detect_r_peaks(filtered)
        beats = self.preprocessor.segment_beats(filtered, r_peaks)

        # Predict each beat
        results = []
        for i, beat in enumerate(beats):
            pred, confidence = self._predict_beat(beat)
            results.append({
                'beat_index': i,
                'r_peak_sample': r_peaks[i],
                'prediction': self.CLASS_NAMES[pred],
                'confidence': confidence
            })

        return results
```

---

## Risk Assessment

| Risk | Likelihood | Impact | Early Warning | Mitigation |
|------|------------|--------|---------------|------------|
| Class imbalance affects model | High | High | Poor minority class recall | Use SMOTE, class weights, focal loss |
| Overfitting to MIT-BIH | Medium | High | Val/test gap >5% | Inter-patient split, regularization |
| GPU memory issues | Medium | Medium | CUDA OOM errors | Reduce batch size, gradient checkpointing |
| Poor R-peak detection | Low | High | Many segmentation errors | Use neurokit2 as fallback, manual QC |
| Model not interpretable | Medium | Medium | Stakeholder concerns | Prioritize SHAP/Grad-CAM early |

---

## Testing Strategy

### Unit Tests
- `test_data_loader.py`: Verify record loading, annotation mapping
- `test_preprocessing.py`: Verify filter outputs, R-peak detection accuracy
- `test_features.py`: Verify feature calculations against known values

### Integration Tests
- End-to-end pipeline from raw signal to prediction
- Cross-validation reproducibility

### Validation Tests
- Compare metrics to published benchmarks
- Visual inspection of processed signals

### First Three Tests to Write:
```python
# tests/test_preprocessing.py

def test_bandpass_filter_removes_noise():
    """Verify bandpass filter attenuates frequencies outside 0.5-40Hz."""
    preprocessor = ECGPreprocessor(fs=360)
    # Create test signal with known frequency components
    t = np.linspace(0, 1, 360)
    signal = np.sin(2*np.pi*10*t) + 0.5*np.sin(2*np.pi*100*t)
    filtered = preprocessor.bandpass_filter(signal)
    # 100Hz component should be attenuated
    assert np.std(filtered) < np.std(signal)

def test_r_peak_detection_accuracy():
    """Verify R-peak detection achieves >99% sensitivity."""
    # Load known record with annotations
    # Compare detected peaks to annotations
    pass

def test_beat_segmentation_shape():
    """Verify beat segmentation produces correct output shape."""
    preprocessor = ECGPreprocessor(fs=360)
    signal = np.random.randn(3600)
    r_peaks = np.array([500, 1000, 1500, 2000, 2500, 3000])
    beats = preprocessor.segment_beats(signal, r_peaks)
    assert beats.shape == (6, 360)
```

---

## First Concrete Task

**File to create:** `scripts/download_data.py`

**Function signature:**
```python
def download_mitbih(data_dir: str = './data') -> None:
    """Download MIT-BIH Arrhythmia Database from PhysioNet."""
```

**Starter code:**
```python
#!/usr/bin/env python3
"""Download MIT-BIH Arrhythmia Database from PhysioNet."""

import os
import wfdb

def download_mitbih(data_dir: str = './data') -> None:
    """Download MIT-BIH Arrhythmia Database from PhysioNet.

    Args:
        data_dir: Directory to save the database files.
    """
    os.makedirs(data_dir, exist_ok=True)

    print("Downloading MIT-BIH Arrhythmia Database...")
    print("This may take several minutes...")

    wfdb.dl_database('mitdb', data_dir)

    print(f"Download complete. Files saved to: {data_dir}")

    # Verify download
    records = wfdb.get_record_list('mitdb')
    print(f"Downloaded {len(records)} records")


if __name__ == '__main__':
    download_mitbih()
```

**Verification:**
```bash
python scripts/download_data.py
ls -la data/  # Should show .dat, .hea, .atr files
```

**First commit message:**
```
Add MIT-BIH database download script

Implement download_data.py using wfdb library to fetch
the MIT-BIH Arrhythmia Database from PhysioNet.
```
