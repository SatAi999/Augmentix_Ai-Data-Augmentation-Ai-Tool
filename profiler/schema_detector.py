"""
Schema Detection Module

Automatically detects column types, semantic roles, and data characteristics.
Pure statistical analysis - NO LLM involvement in detection.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum


class ColumnType(Enum):
    """Column type enumeration"""
    IDENTIFIER = "identifier"
    NUMERIC_CONTINUOUS = "numeric_continuous"
    NUMERIC_DISCRETE = "numeric_discrete"
    CATEGORICAL_BINARY = "categorical_binary"
    CATEGORICAL_NOMINAL = "categorical_nominal"
    CATEGORICAL_ORDINAL = "categorical_ordinal"
    DATETIME = "datetime"
    TEXT = "text"


@dataclass
class ColumnProfile:
    """Comprehensive column profile"""
    name: str
    type: ColumnType
    dtype: str
    unique_count: int
    unique_ratio: float
    missing_count: int
    missing_ratio: float
    
    # Numeric statistics
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    q25: Optional[float] = None
    q75: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    
    # Categorical statistics
    mode: Optional[Any] = None
    mode_frequency: Optional[int] = None
    cardinality: Optional[int] = None
    
    # Detection flags
    is_id: bool = False
    is_constant: bool = False
    is_target_candidate: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        result = asdict(self)
        result['type'] = self.type.value
        return result


class SchemaDetector:
    """
    Automatic schema detection for tabular data.
    
    Detects:
    - Column types (numeric, categorical, datetime, ID)
    - Statistical properties
    - ID columns
    - Target candidates
    - Data quality issues
    """
    
    def __init__(
        self,
        id_threshold: float = 0.95,
        categorical_threshold: int = 20,
        binary_threshold: int = 2
    ):
        """
        Initialize schema detector.
        
        Args:
            id_threshold: Unique ratio threshold for ID detection
            categorical_threshold: Max unique values for categorical
            binary_threshold: Unique values for binary detection
        """
        self.id_threshold = id_threshold
        self.categorical_threshold = categorical_threshold
        self.binary_threshold = binary_threshold
        
    def detect_schema(self, df: pd.DataFrame) -> Dict[str, ColumnProfile]:
        """
        Detect schema for entire dataframe.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dictionary mapping column names to profiles
        """
        profiles = {}
        
        for col in df.columns:
            profiles[col] = self._profile_column(df, col)
            
        return profiles
    
    def _profile_column(self, df: pd.DataFrame, col: str) -> ColumnProfile:
        """Profile a single column"""
        series = df[col]
        
        # Basic statistics
        unique_count = series.nunique()
        unique_ratio = unique_count / len(series) if len(series) > 0 else 0
        missing_count = series.isna().sum()
        missing_ratio = missing_count / len(series) if len(series) > 0 else 0
        
        # Detect type
        col_type = self._detect_type(series, unique_count, unique_ratio)
        
        # Create base profile
        profile = ColumnProfile(
            name=col,
            type=col_type,
            dtype=str(series.dtype),
            unique_count=unique_count,
            unique_ratio=unique_ratio,
            missing_count=missing_count,
            missing_ratio=missing_ratio
        )
        
        # Add type-specific statistics
        if col_type in [ColumnType.NUMERIC_CONTINUOUS, ColumnType.NUMERIC_DISCRETE]:
            self._add_numeric_stats(series, profile)
        elif col_type in [ColumnType.CATEGORICAL_BINARY, ColumnType.CATEGORICAL_NOMINAL]:
            self._add_categorical_stats(series, profile)
        
        # Detection flags
        profile.is_id = self._is_identifier(series, unique_ratio)
        profile.is_constant = unique_count <= 1
        profile.is_target_candidate = self._is_target_candidate(series, col)
        
        return profile
    
    def _detect_type(
        self,
        series: pd.Series,
        unique_count: int,
        unique_ratio: float
    ) -> ColumnType:
        """Detect column type"""
        
        # Check for datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return ColumnType.DATETIME
        
        # Check for numeric
        if pd.api.types.is_numeric_dtype(series):
            # Check if discrete (integer-like)
            if series.dropna().apply(lambda x: float(x).is_integer()).all():
                if unique_count <= self.binary_threshold:
                    return ColumnType.CATEGORICAL_BINARY
                elif unique_count <= self.categorical_threshold:
                    return ColumnType.NUMERIC_DISCRETE
                else:
                    return ColumnType.NUMERIC_DISCRETE
            else:
                return ColumnType.NUMERIC_CONTINUOUS
        
        # Check for categorical
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
            if unique_count <= self.binary_threshold:
                return ColumnType.CATEGORICAL_BINARY
            elif unique_count <= self.categorical_threshold:
                return ColumnType.CATEGORICAL_NOMINAL
            elif unique_ratio > self.id_threshold:
                return ColumnType.IDENTIFIER
            else:
                return ColumnType.TEXT
        
        return ColumnType.TEXT
    
    def _add_numeric_stats(self, series: pd.Series, profile: ColumnProfile) -> None:
        """Add numeric statistics to profile"""
        clean_series = series.dropna()
        
        if len(clean_series) > 0:
            profile.mean = float(clean_series.mean())
            profile.std = float(clean_series.std())
            profile.min = float(clean_series.min())
            profile.max = float(clean_series.max())
            profile.median = float(clean_series.median())
            profile.q25 = float(clean_series.quantile(0.25))
            profile.q75 = float(clean_series.quantile(0.75))
            
            # Skewness and kurtosis
            try:
                from scipy import stats
                profile.skewness = float(stats.skew(clean_series))
                profile.kurtosis = float(stats.kurtosis(clean_series))
            except:
                pass
    
    def _add_categorical_stats(self, series: pd.Series, profile: ColumnProfile) -> None:
        """Add categorical statistics to profile"""
        value_counts = series.value_counts()
        
        if len(value_counts) > 0:
            profile.mode = value_counts.index[0]
            profile.mode_frequency = int(value_counts.iloc[0])
            profile.cardinality = len(value_counts)
    
    def _is_identifier(self, series: pd.Series, unique_ratio: float) -> bool:
        """Check if column is an identifier"""
        # High uniqueness
        if unique_ratio > self.id_threshold:
            return True
        
        # Check for ID-like patterns
        if series.dtype == 'object':
            sample = series.dropna().head(100).astype(str)
            
            # Check for ID prefixes
            id_patterns = ['id', 'key', 'uuid', 'code', 'number']
            col_lower = series.name.lower()
            
            if any(pattern in col_lower for pattern in id_patterns):
                return True
        
        return False
    
    def _is_target_candidate(self, series: pd.Series, col_name: str) -> bool:
        """Check if column is a potential target variable"""
        # Binary with reasonable balance
        if series.nunique() == 2:
            value_counts = series.value_counts()
            balance = min(value_counts) / max(value_counts)
            
            if balance > 0.1:  # At least 10% minority class
                # Check for target-like names
                target_keywords = ['target', 'label', 'class', 'outcome', 
                                   'default', 'churn', 'fraud', 'risk']
                
                if any(kw in col_name.lower() for kw in target_keywords):
                    return True
        
        return False
    
    def generate_summary(self, profiles: Dict[str, ColumnProfile]) -> Dict[str, Any]:
        """Generate summary statistics"""
        
        type_counts = {}
        for profile in profiles.values():
            type_name = profile.type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1
        
        id_columns = [p.name for p in profiles.values() if p.is_id]
        target_candidates = [p.name for p in profiles.values() if p.is_target_candidate]
        
        total_missing = sum(p.missing_count for p in profiles.values())
        total_cells = sum(p.missing_count + (len(profiles) - p.missing_count) for p in profiles.values())
        
        return {
            'num_columns': len(profiles),
            'type_distribution': type_counts,
            'id_columns': id_columns,
            'target_candidates': target_candidates,
            'total_missing_cells': total_missing,
            'missing_ratio': total_missing / total_cells if total_cells > 0 else 0
        }


if __name__ == "__main__":
    # Test the schema detector
    df = pd.read_csv("../data/sample.csv")
    
    detector = SchemaDetector()
    profiles = detector.detect_schema(df)
    
    print("=== SCHEMA DETECTION RESULTS ===\n")
    for col_name, profile in profiles.items():
        print(f"{col_name}:")
        print(f"  Type: {profile.type.value}")
        print(f"  Unique: {profile.unique_count} ({profile.unique_ratio:.2%})")
        if profile.is_id:
            print(f"  ⚠️  Identified as ID column")
        if profile.is_target_candidate:
            print(f"  🎯 Target candidate")
        print()
    
    summary = detector.generate_summary(profiles)
    print("\n=== SUMMARY ===")
    print(f"Total columns: {summary['num_columns']}")
    print(f"Type distribution: {summary['type_distribution']}")
    print(f"ID columns: {summary['id_columns']}")
    print(f"Target candidates: {summary['target_candidates']}")
