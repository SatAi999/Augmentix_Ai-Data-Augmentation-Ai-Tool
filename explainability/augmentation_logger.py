"""
Augmentation Logger Module

Logs all augmentation operations for full transparency.
"""

import pandas as pd
import json
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict, field


@dataclass
class AugmentationEvent:
    """Single augmentation event"""
    timestamp: str
    event_type: str  # 'column_augmentation', 'row_generation', 'validation', etc.
    column: Optional[str] = None
    method: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    n_samples_generated: int = 0
    success: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AugmentationLogger:
    """
    Comprehensive logging of augmentation operations.
    
    Tracks:
    - Which columns were augmented
    - What methods were used
    - Parameters and configurations
    - Success/failure of operations
    - Validation results
    - Performance metrics
    """
    
    def __init__(self):
        """Initialize logger"""
        self.events: List[AugmentationEvent] = []
        self.session_start = datetime.now().isoformat()
        self.metadata = {}
    
    def log_column_augmentation(
        self,
        column: str,
        method: str,
        n_samples: int,
        parameters: Optional[Dict[str, Any]] = None,
        success: bool = True
    ) -> None:
        """
        Log column augmentation.
        
        Args:
            column: Column name
            method: Augmentation method
            n_samples: Number of samples generated
            parameters: Method parameters
            success: Whether operation succeeded
        """
        event = AugmentationEvent(
            timestamp=datetime.now().isoformat(),
            event_type='column_augmentation',
            column=column,
            method=method,
            parameters=parameters or {},
            n_samples_generated=n_samples,
            success=success
        )
        
        self.events.append(event)
    
    def log_validation(
        self,
        validation_type: str,
        results: Dict[str, Any],
        passed: bool
    ) -> None:
        """
        Log validation step.
        
        Args:
            validation_type: Type of validation
            results: Validation results
            passed: Whether validation passed
        """
        event = AugmentationEvent(
            timestamp=datetime.now().isoformat(),
            event_type='validation',
            method=validation_type,
            success=passed,
            metadata=results
        )
        
        self.events.append(event)
    
    def log_performance(
        self,
        original_metrics: Dict[str, float],
        augmented_metrics: Dict[str, float]
    ) -> None:
        """
        Log performance comparison.
        
        Args:
            original_metrics: Original model metrics
            augmented_metrics: Augmented model metrics
        """
        event = AugmentationEvent(
            timestamp=datetime.now().isoformat(),
            event_type='performance_comparison',
            metadata={
                'original': original_metrics,
                'augmented': augmented_metrics
            }
        )
        
        self.events.append(event)
    
    def log_constraint_violation(
        self,
        rule_name: str,
        n_violations: int,
        details: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log constraint violations.
        
        Args:
            rule_name: Name of violated rule
            n_violations: Number of violations
            details: Additional details
        """
        event = AugmentationEvent(
            timestamp=datetime.now().isoformat(),
            event_type='constraint_violation',
            method=rule_name,
            n_samples_generated=n_violations,
            success=False,
            metadata=details or {}
        )
        
        self.events.append(event)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get augmentation summary"""
        
        total_events = len(self.events)
        successful = sum(1 for e in self.events if e.success)
        failed = total_events - successful
        
        # Count by event type
        event_types = {}
        for event in self.events:
            event_types[event.event_type] = event_types.get(event.event_type, 0) + 1
        
        # Total samples generated
        total_samples = sum(
            e.n_samples_generated for e in self.events 
            if e.event_type == 'column_augmentation'
        )
        
        # Columns augmented
        augmented_columns = list(set(
            e.column for e in self.events 
            if e.event_type == 'column_augmentation' and e.column
        ))
        
        return {
            'session_start': self.session_start,
            'total_events': total_events,
            'successful_events': successful,
            'failed_events': failed,
            'event_type_counts': event_types,
            'total_samples_generated': total_samples,
            'augmented_columns': augmented_columns,
            'n_augmented_columns': len(augmented_columns)
        }
    
    def get_timeline(self) -> List[Dict[str, Any]]:
        """Get chronological timeline of events"""
        return [e.to_dict() for e in self.events]
    
    def export_to_json(self, filepath: str) -> None:
        """
        Export log to JSON file.
        
        Args:
            filepath: Output file path
        """
        log_data = {
            'summary': self.get_summary(),
            'timeline': self.get_timeline()
        }
        
        with open(filepath, 'w') as f:
            json.dump(log_data, f, indent=2)
    
    def get_column_augmentation_history(self, column: str) -> List[Dict[str, Any]]:
        """
        Get augmentation history for specific column.
        
        Args:
            column: Column name
            
        Returns:
            List of events for this column
        """
        return [
            e.to_dict() for e in self.events
            if e.column == column and e.event_type == 'column_augmentation'
        ]


if __name__ == "__main__":
    # Test augmentation logger
    print("=== AUGMENTATION LOGGER TEST ===\n")
    
    logger = AugmentationLogger()
    
    # Log some events
    logger.log_column_augmentation(
        column='age',
        method='gaussian_noise',
        n_samples=100,
        parameters={'intensity': 0.1},
        success=True
    )
    
    logger.log_column_augmentation(
        column='income',
        method='kde',
        n_samples=100,
        parameters={'bandwidth': 'scott'},
        success=True
    )
    
    logger.log_validation(
        validation_type='distribution_test',
        results={'ks_statistic': 0.05, 'p_value': 0.8},
        passed=True
    )
    
    logger.log_performance(
        original_metrics={'accuracy': 0.85, 'f1': 0.83},
        augmented_metrics={'accuracy': 0.88, 'f1': 0.86}
    )
    
    # Get summary
    summary = logger.get_summary()
    print("Summary:")
    print(json.dumps(summary, indent=2))
    
    print("\nColumn history for 'age':")
    print(json.dumps(logger.get_column_augmentation_history('age'), indent=2))
