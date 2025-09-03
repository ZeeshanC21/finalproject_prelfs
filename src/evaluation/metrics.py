"""
Evaluation Metrics Module

This module contains comprehensive evaluation metrics specifically designed
for RUL (Remaining Useful Life) prediction tasks.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional


class RULMetrics:
    """Collection of RUL-specific evaluation metrics"""
    
    @staticmethod
    def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray, 
                             s1: float = 10.0, s2: float = 13.0) -> float:
        """
        Calculate NASA's asymmetric scoring function
        
        This is the official scoring metric used in NASA C-MAPSS challenge.
        Late predictions (predicted < actual) are penalized more heavily.
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            s1: Parameter for late prediction penalty (default: 10)
            s2: Parameter for early prediction penalty (default: 13)
            
        Returns:
            NASA asymmetric score (lower is better)
        """
        d = y_pred - y_true  # positive when prediction is early
        scores = np.where(d < 0, np.exp(-d/s1) - 1, np.exp(d/s2) - 1)
        return np.mean(scores)
    
    @staticmethod
    def prediction_bias_analysis(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Analyze prediction bias (early vs late predictions)
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            
        Returns:
            Dictionary with bias analysis results
        """
        errors = y_pred - y_true
        
        early_predictions = errors > 0
        late_predictions = errors < 0
        
        return {
            'early_predictions_count': np.sum(early_predictions),
            'late_predictions_count': np.sum(late_predictions),
            'early_predictions_pct': np.mean(early_predictions) * 100,
            'late_predictions_pct': np.mean(late_predictions) * 100,
            'mean_early_error': np.mean(errors[early_predictions]) if np.any(early_predictions) else 0,
            'mean_late_error': np.mean(errors[late_predictions]) if np.any(late_predictions) else 0,
            'bias_ratio': np.sum(early_predictions) / np.sum(late_predictions) if np.sum(late_predictions) > 0 else float('inf')
        }
    
    @staticmethod
    def prognostic_horizon_analysis(y_true: np.ndarray, y_pred: np.ndarray, 
                                   tolerance: float = 0.1) -> Dict:
        """
        Analyze prognostic horizon - how far in advance accurate predictions can be made
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            tolerance: Acceptable relative error tolerance
            
        Returns:
            Dictionary with prognostic horizon analysis
        """
        relative_errors = np.abs(y_pred - y_true) / (y_true + 1e-8)  # Add small epsilon to avoid division by zero
        accurate_predictions = relative_errors <= tolerance
        
        # Analyze accuracy across different RUL ranges
        rul_ranges = [(0, 30), (30, 80), (80, 130), (130, float('inf'))]
        range_accuracy = {}
        
        for low, high in rul_ranges:
            mask = (y_true >= low) & (y_true < high)
            if np.any(mask):
                range_name = f'RUL_{low}_{high}' if high != float('inf') else f'RUL_{low}_plus'
                range_accuracy[range_name] = {
                    'accuracy_pct': np.mean(accurate_predictions[mask]) * 100,
                    'count': np.sum(mask),
                    'mean_error': np.mean(relative_errors[mask])
                }
        
        return {
            'overall_accuracy_pct': np.mean(accurate_predictions) * 100,
            'tolerance_used': tolerance,
            'range_accuracy': range_accuracy,
            'median_relative_error': np.median(relative_errors)
        }
    
    @staticmethod
    def maintenance_decision_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                   maintenance_threshold: float = 30.0) -> Dict:
        """
        Calculate metrics relevant for maintenance decision making
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            maintenance_threshold: RUL threshold for maintenance decisions
            
        Returns:
            Dictionary with maintenance decision metrics
        """
        # True maintenance needs
        true_maintenance_needed = y_true <= maintenance_threshold
        pred_maintenance_needed = y_pred <= maintenance_threshold
        
        # Confusion matrix for maintenance decisions
        tp = np.sum(true_maintenance_needed & pred_maintenance_needed)  # Correct maintenance prediction
        fp = np.sum(~true_maintenance_needed & pred_maintenance_needed)  # Unnecessary maintenance
        tn = np.sum(~true_maintenance_needed & ~pred_maintenance_needed)  # Correct no-maintenance
        fn = np.sum(true_maintenance_needed & ~pred_maintenance_needed)  # Missed maintenance
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'maintenance_threshold': maintenance_threshold,
            'true_positive': tp,
            'false_positive': fp,
            'true_negative': tn,
            'false_negative': fn,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': (tp + tn) / len(y_true),
            'missed_maintenance_rate': fn / (tp + fn) if (tp + fn) > 0 else 0,
            'unnecessary_maintenance_rate': fp / (fp + tn) if (fp + tn) > 0 else 0
        }


class ComprehensiveEvaluator:
    """Main evaluation class that provides comprehensive model assessment"""
    
    def __init__(self):
        self.rul_metrics = RULMetrics()
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      model_name: str = "Model") -> Dict:
        """
        Perform comprehensive model evaluation
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            model_name: Name of the model being evaluated
            
        Returns:
            Dictionary with all evaluation metrics
        """
        # Basic regression metrics
        basic_metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2_Score': r2_score(y_true, y_pred),
            'Mean_Error': np.mean(y_pred - y_true),
            'Std_Error': np.std(y_pred - y_true),
            'Max_Error': np.max(np.abs(y_pred - y_true)),
            'MAPE': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        }
        
        # RUL-specific metrics
        nasa_score = self.rul_metrics.nasa_asymmetric_score(y_true, y_pred)
        bias_analysis = self.rul_metrics.prediction_bias_analysis(y_true, y_pred)
        horizon_analysis = self.rul_metrics.prognostic_horizon_analysis(y_true, y_pred)
        
        # Maintenance decision metrics for different thresholds
        maintenance_metrics = {}
        for threshold in [20, 30, 50]:
            maintenance_metrics[f'maintenance_{threshold}'] = self.rul_metrics.maintenance_decision_metrics(
                y_true, y_pred, threshold
            )
        
        # Combine all metrics
        evaluation_results = {
            'model_name': model_name,
            'basic_metrics': basic_metrics,
            'nasa_score': nasa_score,
            'bias_analysis': bias_analysis,
            'prognostic_horizon': horizon_analysis,
            'maintenance_metrics': maintenance_metrics,
            'evaluation_timestamp': pd.Timestamp.now(),
            'sample_count': len(y_true)
        }
        
        return evaluation_results
    
    def compare_models(self, evaluations: List[Dict], 
                      primary_metric: str = 'nasa_score') -> pd.DataFrame:
        """
        Compare multiple model evaluations
        
        Args:
            evaluations: List of evaluation dictionaries
            primary_metric: Metric to use for primary ranking
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for eval_result in evaluations:
            model_name = eval_result['model_name']
            basic_metrics = eval_result['basic_metrics']
            
            row = {
                'Model': model_name,
                'RMSE': basic_metrics['RMSE'],
                'MAE': basic_metrics['MAE'],
                'R2_Score': basic_metrics['R2_Score'],
                'NASA_Score': eval_result['nasa_score'],
                'Early_Pred_Pct': eval_result['bias_analysis']['early_predictions_pct'],
                'Late_Pred_Pct': eval_result['bias_analysis']['late_predictions_pct'],
                'Overall_Accuracy': eval_result['prognostic_horizon']['overall_accuracy_pct'],
                'Maintenance_F1': eval_result['maintenance_metrics']['maintenance_30']['f1_score'],
                'Sample_Count': eval_result['sample_count']
            }
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by primary metric (lower is better for most metrics)
        ascending = primary_metric not in ['R2_Score', 'Overall_Accuracy', 'Maintenance_F1']
        comparison_df = comparison_df.sort_values(primary_metric, ascending=ascending)
        
        return comparison_df
    
    def generate_evaluation_summary(self, evaluation_results: Dict) -> str:
        """
        Generate human-readable evaluation summary
        
        Args:
            evaluation_results: Results from evaluate_model
            
        Returns:
            Formatted string summary
        """
        basic = evaluation_results['basic_metrics']
        bias = evaluation_results['bias_analysis']
        horizon = evaluation_results['prognostic_horizon']
        maintenance = evaluation_results['maintenance_metrics']['maintenance_30']
        
        summary = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                     MODEL EVALUATION SUMMARY                                ║
║                   Model: {evaluation_results['model_name']:<30}                   ║
╠══════════════════════════════════════════════════════════════════════════════╣

📊 BASIC PERFORMANCE METRICS
   • RMSE: {basic['RMSE']:.2f} cycles
   • MAE: {basic['MAE']:.2f} cycles
   • R² Score: {basic['R2_Score']:.3f}
   • NASA Score: {evaluation_results['nasa_score']:.4f}
   • Mean Absolute Percentage Error: {basic['MAPE']:.1f}%

📈 PREDICTION BIAS ANALYSIS
   • Early Predictions: {bias['early_predictions_pct']:.1f}% (avg error: {bias['mean_early_error']:.1f})
   • Late Predictions: {bias['late_predictions_pct']:.1f}% (avg error: {bias['mean_late_error']:.1f})
   • Bias Ratio (Early/Late): {bias['bias_ratio']:.2f}

🎯 PROGNOSTIC ACCURACY
   • Overall Accuracy (10% tolerance): {horizon['overall_accuracy_pct']:.1f}%
   • Median Relative Error: {horizon['median_relative_error']:.3f}

🔧 MAINTENANCE DECISION PERFORMANCE (30-cycle threshold)
   • Precision: {maintenance['precision']:.3f}
   • Recall: {maintenance['recall']:.3f}
   • F1-Score: {maintenance['f1_score']:.3f}
   • Missed Maintenance Rate: {maintenance['missed_maintenance_rate']:.1%}
   • Unnecessary Maintenance Rate: {maintenance['unnecessary_maintenance_rate']:.1%}

📋 SUMMARY
   • Total Samples: {evaluation_results['sample_count']:,}
   • Evaluation Date: {evaluation_results['evaluation_timestamp'].strftime('%Y-%m-%d %H:%M')}
   
╚══════════════════════════════════════════════════════════════════════════════╝
        """
        
        return summary
    
    def cross_validation_summary(self, cv_evaluations: List[Dict]) -> Dict:
        """
        Summarize cross-validation results
        
        Args:
            cv_evaluations: List of evaluation results from each CV fold
            
        Returns:
            Dictionary with CV summary statistics
        """
        metrics_to_aggregate = ['RMSE', 'MAE', 'R2_Score', 'nasa_score']
        
        cv_summary = {}
        
        for metric in metrics_to_aggregate:
            values = []
            for eval_result in cv_evaluations:
                if metric == 'nasa_score':
                    values.append(eval_result[metric])
                else:
                    values.append(eval_result['basic_metrics'][metric])
            
            cv_summary[metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'fold_values': values
            }
        
        return cv_summary