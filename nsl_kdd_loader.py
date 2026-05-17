"""
NSL-KDD Dataset Loader
======================
Handles loading, preprocessing, encoding, and normalization of the NSL-KDD dataset.
Supports both KDDTrain+ and KDDTest+ formats as well as CSV variants.

NSL-KDD features 41 attributes per connection record and a class label.
Attack categories: DoS, Probe, R2L, U2R
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional, Union
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Feature schema for NSL-KDD
# ------------------------------------------------------------------

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

NUMERIC_FEATURES = [c for c in NSL_KDD_COLUMNS if c not in CATEGORICAL_FEATURES + ["label", "difficulty_level"]]

# Attack-category mapping (coarse-grained 5-class problem)
ATTACK_CATEGORIES = {
    "normal": "normal",
    # DoS
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "apache2": "dos", "udpstorm": "dos",
    "processtable": "dos", "worm": "dos",
    # Probe
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "satan": "probe", "mscan": "probe", "saint": "probe",
    # R2L
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "sendmail": "r2l", "named": "r2l", "snmpgetattack": "r2l",
    "snmpguess": "r2l", "xlock": "r2l", "xsnoop": "r2l", "httptunnel": "r2l",
    # U2R
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r",
    "rootkit": "u2r", "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}

# Known protocol/service/flag values from the full dataset
KNOWN_PROTOCOLS = ["tcp", "udp", "icmp"]
KNOWN_FLAGS = ["SF", "S0", "REJ", "RSTO", "RSTR", "SH", "S1", "S2", "S3",
               "OTH", "RSTOS0"]


class NSLKDDLoader:
    """
    Loads and preprocesses the NSL-KDD dataset for use with PyTorch or scikit-learn.

    Parameters
    ----------
    binary_classification : bool
        If True, labels become {normal=0, attack=1}. If False, 5-class problem.
    scaler_type : str
        One of 'standard', 'minmax', or 'none'.
    drop_difficulty : bool
        Whether to drop the difficulty_level column (usually yes).
    """

    def __init__(
        self,
        binary_classification: bool = True,
        scaler_type: str = "standard",
        drop_difficulty: bool = True,
    ):
        self.binary_classification = binary_classification
        self.scaler_type = scaler_type
        self.drop_difficulty = drop_difficulty

        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._scaler: Optional[Union[StandardScaler, MinMaxScaler]] = None
        self._label_encoder_y = LabelEncoder()
        self._fitted = False
        self.feature_names_: List[str] = []
        self.n_features_: int = 0
        self.n_classes_: int = 2 if binary_classification else 5
        self.class_names_: List[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_file(self, path: str, has_header: bool = True) -> pd.DataFrame:
        """Load a CSV / NSL-KDD formatted file into a DataFrame."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset file not found: {path}")

        if has_header:
            df = pd.read_csv(path)
            # Handle files that lack all 43 columns
            if len(df.columns) == 42:
                df.columns = NSL_KDD_COLUMNS[:-1]  # no difficulty_level
            elif len(df.columns) == 41:
                df.columns = NSL_KDD_COLUMNS[:-2]  # no label / difficulty
            else:
                # Try to use existing header; rename if mismatch
                existing = list(df.columns)
                if "label" not in existing and "attack_type" in existing:
                    df = df.rename(columns={"attack_type": "label"})
        else:
            ncols = None
            with open(path) as f:
                ncols = len(f.readline().split(","))
            if ncols == 43:
                df = pd.read_csv(path, names=NSL_KDD_COLUMNS, header=None)
            elif ncols == 42:
                df = pd.read_csv(path, names=NSL_KDD_COLUMNS[:-1], header=None)
            else:
                df = pd.read_csv(path, names=NSL_KDD_COLUMNS[:ncols], header=None)

        logger.info(f"Loaded {len(df)} records from {path}")
        return df

    def fit_transform(
        self, train_path: str, has_header: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load, fit encoders/scaler, and transform training data."""
        df = self.load_file(train_path, has_header=has_header)
        X, y = self._preprocess(df, fit=True)
        self._fitted = True
        logger.info(f"Fit complete. X shape: {X.shape}, unique labels: {np.unique(y)}")
        return X, y

    def transform(self, path: str, has_header: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Transform test/validation data using already-fitted encoders."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform() on training data first.")
        df = self.load_file(path, has_header=has_header)
        return self._preprocess(df, fit=False)

    def transform_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Transform an already-loaded DataFrame (e.g., after filtering)."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform() on training data first.")
        return self._preprocess(df, fit=False)

    def get_train_test_split(
        self,
        path: str,
        test_size: float = 0.2,
        random_state: int = 42,
        has_header: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-file workflow: load, fit, split into train/test."""
        X, y = self.fit_transform(path, has_header=has_header)
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _preprocess(self, df: pd.DataFrame, fit: bool) -> Tuple[np.ndarray, np.ndarray]:
        df = df.copy()

        # Drop difficulty_level if present
        if self.drop_difficulty and "difficulty_level" in df.columns:
            df.drop(columns=["difficulty_level"], inplace=True)

        # Extract and encode labels
        if "label" not in df.columns:
            raise ValueError("DataFrame must contain a 'label' column.")
        y_raw = df.pop("label").astype(str).str.strip().str.rstrip(".")
        y = self._encode_labels(y_raw, fit=fit)

        # Encode categorical features
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                continue
            df[col] = df[col].astype(str).str.strip()
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self._label_encoders[col] = le
            else:
                le = self._label_encoders[col]
                # Handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].apply(lambda v: v if v in known else le.classes_[0])
                df[col] = le.transform(df[col])

        # Convert everything to float
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

        # Scale numeric features
        X = df.values.astype(np.float32)
        if fit:
            self.feature_names_ = list(df.columns)
            self.n_features_ = X.shape[1]
            if self.scaler_type == "standard":
                self._scaler = StandardScaler()
                X = self._scaler.fit_transform(X)
            elif self.scaler_type == "minmax":
                self._scaler = MinMaxScaler()
                X = self._scaler.fit_transform(X)
        else:
            if self._scaler is not None:
                X = self._scaler.transform(X)

        return X.astype(np.float32), y

    def _encode_labels(self, y_raw: pd.Series, fit: bool) -> np.ndarray:
        if self.binary_classification:
            y = (y_raw != "normal").astype(np.int64).values
            if fit:
                self.class_names_ = ["normal", "attack"]
            return y
        else:
            # Map to 5-class category
            y_cat = y_raw.map(lambda v: ATTACK_CATEGORIES.get(v, "unknown"))
            if fit:
                self._label_encoder_y.fit(sorted(y_cat.unique()))
                self.class_names_ = list(self._label_encoder_y.classes_)
            # Handle unseen
            known = set(self._label_encoder_y.classes_)
            y_cat = y_cat.apply(lambda v: v if v in known else self._label_encoder_y.classes_[0])
            return self._label_encoder_y.transform(y_cat).astype(np.int64)

    def inverse_transform_labels(self, y: np.ndarray) -> List[str]:
        """Convert integer labels back to string class names."""
        if self.binary_classification:
            return ["normal" if v == 0 else "attack" for v in y]
        return list(self._label_encoder_y.inverse_transform(y))

    def get_feature_importance_mask(self, top_k: int = 20) -> np.ndarray:
        """
        Returns a boolean mask for the top-k most important features
        based on the NSL-KDD literature (hardcoded ranking for speed).
        """
        important = [
            "dst_host_srv_count", "dst_host_count", "count", "srv_count",
            "same_srv_rate", "dst_host_same_srv_rate", "serror_rate",
            "dst_host_serror_rate", "srv_serror_rate", "dst_host_srv_serror_rate",
            "src_bytes", "dst_bytes", "logged_in", "flag", "service",
            "protocol_type", "duration", "rerror_rate", "dst_host_rerror_rate",
            "dst_host_diff_srv_rate",
        ]
        mask = np.zeros(self.n_features_, dtype=bool)
        for name in important[:top_k]:
            if name in self.feature_names_:
                idx = self.feature_names_.index(name)
                mask[idx] = True
        return mask

    def describe(self) -> None:
        """Print a summary of loader state."""
        print(f"NSLKDDLoader")
        print(f"  Binary classification : {self.binary_classification}")
        print(f"  Scaler                : {self.scaler_type}")
        print(f"  Fitted                : {self._fitted}")
        if self._fitted:
            print(f"  n_features            : {self.n_features_}")
            print(f"  n_classes             : {self.n_classes_}")
            print(f"  Class names           : {self.class_names_}")


# ------------------------------------------------------------------
# Convenience function for quick use in other modules
# ------------------------------------------------------------------

def load_nsl_kdd(
    train_path: str,
    test_path: Optional[str] = None,
    binary: bool = True,
    scaler: str = "standard",
    test_size: float = 0.2,
    random_state: int = 42,
    has_header: bool = True,
) -> Dict:
    """
    High-level helper that returns a dict with train/val/test splits
    and the fitted loader object.

    Returns
    -------
    dict with keys: X_train, X_val, X_test, y_train, y_val, y_test, loader
    """
    loader = NSLKDDLoader(binary_classification=binary, scaler_type=scaler)

    if test_path is not None:
        X_train_full, y_train_full = loader.fit_transform(train_path, has_header=has_header)
        X_test, y_test = loader.transform(test_path, has_header=has_header)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full,
            test_size=0.15, random_state=random_state, stratify=y_train_full
        )
    else:
        X_train_full, y_train_full = loader.fit_transform(train_path, has_header=has_header)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_train_full, y_train_full,
            test_size=test_size, random_state=random_state, stratify=y_train_full
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=0.15, random_state=random_state, stratify=y_temp
        )

    logger.info(
        f"Data splits — train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}"
    )
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "loader": loader,
    }


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_nsl_kdd.csv"
    data = load_nsl_kdd(path, binary=True, has_header=True)
    data["loader"].describe()
    print(f"\nX_train sample:\n{data['X_train'][:3]}")
    print(f"y_train sample: {data['y_train'][:10]}")
