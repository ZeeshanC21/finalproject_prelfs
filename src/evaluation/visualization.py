"""
Visualization Module

This module handles all plotting and visualization functionality
for RUL prediction model results and analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List
from sklearn.metrics import r2_score
import os

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")


class ResultsVisualizer:
    """Main class for generating comprehensive result visualizations"""
    
    def __init__(self, output_dir: str = 'plots'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_comprehensive_results(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                 history: Optional = None, title: str = "RUL Prediction Results",
                                 save_plots: bool = True) -> Dict:
        """
        Create comprehensive result visualizations
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            history: Training history object
            title: Main title for the plots
            save_plots: Whether to save plots to disk
            
        Returns:
            Dictionary with calculated metrics
        """
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        
        # 1. Predicted vs Actual scatter plot
        self._plot_prediction_scatter(axes[0, 0], y_true, y_pred)
        
        # 2. Error distribution histogram
        self._plot_error_distribution(axes[0, 1], y_true, y_pred)
        
        # 3. Time series comparison (sample)
        self._plot_time_series_sample(axes[0, 2], y_true, y_pred)
        
        # 4. Training history
        if history:
            self._plot_training_history(axes[1, 0], history)
        else:
            axes[1, 0].text(0.5, 0.5, 'No training history provided', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Training History')
        
        # 5. Error vs RUL level
        self._plot_error_vs_rul_level(axes[1, 1], y_true, y_pred)
        
        # 6. Metrics summary
        metrics = self._plot_metrics_summary(axes[1, 2], y_true, y_pred)
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = self.output_dir / f'{title.lower().replace(" ", "_")}_comprehensive.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📈 Comprehensive plots saved to {plot_path}")
        
        plt.show()
        return metrics
    
    def _plot_prediction_scatter(self, ax, y_true: np.ndarray, y_pred: np.ndarray):
        """Plot predicted vs actual RUL scatter plot"""
        ax.scatter(y_true, y_pred, alpha=0.6, s=20, c='blue', edgecolors='white', linewidth=0.5)
        
        # Perfect prediction line
        min_val, max_val = y_true.min(), y_true.max()
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, alpha=0.8, label='Perfect Prediction')
        
        # Calculate and display R²
        r2 = r2_score(y_true, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                fontsize=10, verticalalignment='top')
        
        ax.set_xlabel('True RUL (cycles)', fontsize=10)
        ax.set_ylabel('Predicted RUL (cycles)', fontsize=10)
        ax.set_title('Predicted vs True RUL', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    def _plot_error_distribution(self, ax, y_true: np.ndarray, y_pred: np.ndarray):
        """Plot error distribution histogram"""
        errors = y_pred - y_true
        
        ax.hist(errors, bins=50, alpha=0.7, density=True, color='skyblue', edgecolor='black', linewidth=0.5)
        ax.axvline(0, color='red', linestyle='--', alpha=0.8, linewidth=2, label='Zero Error')
        
        # Add statistics
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        ax.axvline(mean_error, color='green', linestyle='-', alpha=0.8, linewidth=2, label=f'Mean: {mean_error:.2f}')
        
        ax.set_xlabel('Prediction Error (Predicted - True)', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title('Error Distribution', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add text box with statistics
        stats_text = f'Mean: {mean_error:.2f}\nStd: {std_error:.2f}\nSkew: {pd.Series(errors).skew():.2f}'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
    
    def _plot_time_series_sample(self, ax, y_true: np.ndarray, y_pred: np.ndarray, sample_size: int = 300):
        """Plot time series comparison for a random sample"""
        if len(y_true) > sample_size:
            sample_idx = np.random.choice(len(y_true), sample_size, replace=False)
            sample_idx = np.sort(sample_idx)
        else:
            sample_idx = np.arange(len(y_true))
        
        x_axis = np.arange(len(sample_idx))
        ax.plot(x_axis, y_true[sample_idx], label='True RUL', alpha=0.8, linewidth=1.5, color='blue')
        ax.plot(x_axis, y_pred[sample_idx], label='Predicted RUL', alpha=0.8, linewidth=1.5, color='red')
        
        ax.set_xlabel('Sample Index', fontsize=10)
        ax.set_ylabel('RUL (cycles)', fontsize=10)
        ax.set_title(f'RUL Predictions (Sample of {len(sample_idx)})', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_training_history(self, ax, history):
        """Plot training history"""
        epochs = range(1, len(history.history['loss']) + 1)
        
        ax.plot(epochs, history.history['loss'], 'b-', label='Training Loss', linewidth=2, alpha=0.8)
        if 'val_loss' in history.history:
            ax.plot(epochs, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Loss', fontsize=10)
        ax.set_title('Training History', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Mark best epoch
        if 'val_loss' in history.history:
            best_epoch = np.argmin(history.history['val_loss']) + 1
            best_loss = min(history.history['val_loss'])
            ax.axvline(best_epoch, color='green', linestyle='--', alpha=0.7, label=f'Best Epoch: {best_epoch}')
            ax.text(0.7, 0.9, f'Best Val Loss: {best_loss:.4f}\nAt Epoch: {best_epoch}', 
                   transform=ax.transAxes, fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.8))
    
    def _plot_error_vs_rul_level(self, ax, y_true: np.ndarray, y_pred: np.ndarray):
        """Plot error vs RUL level analysis"""
        errors = y_pred - y_true
        
        # Create RUL bins
        rul_bins = np.linspace(0, y_true.max(), 11)
        bin_indices = np.digitize(y_true, rul_bins)
        
        # Calculate errors for each bin
        bin_errors = []
        bin_labels = []
        for i in range(1, len(rul_bins)):
            mask = bin_indices == i
            if np.any(mask):
                bin_errors.append(errors[mask])
                bin_labels.append(f'{rul_bins[i-1]:.0f}-{rul_bins[i]:.0f}')
        
        # Create box plot
        if bin_errors:
            bp = ax.boxplot(bin_errors, labels=bin_labels, patch_artist=True)
            
            # Color boxes
            colors = plt.cm.viridis(np.linspace(0, 1, len(bp['boxes'])))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        ax.set_xlabel('RUL Range (cycles)', fontsize=10)
        ax.set_ylabel('Prediction Error', fontsize=10)
        ax.set_title('Error vs RUL Level', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
    
    def _plot_metrics_summary(self, ax, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Plot metrics summary and return metrics dictionary"""
        from .metrics import ComprehensiveEvaluator
        
        evaluator = ComprehensiveEvaluator()
        evaluation_results = evaluator.evaluate_model(y_true, y_pred)
        
        # Extract key metrics
        basic_metrics = evaluation_results['basic_metrics']
        
        metrics_text = f"""
PERFORMANCE METRICS

Regression Metrics:
• RMSE: {basic_metrics['RMSE']:.2f}
• MAE: {basic_metrics['MAE']:.2f}
• R²: {basic_metrics['R2_Score']:.3f}
• MAPE: {basic_metrics['MAPE']:.1f}%

NASA Score: {evaluation_results['nasa_score']:.4f}

Prediction Bias:
• Early: {evaluation_results['bias_analysis']['early_predictions_pct']:.1f}%
• Late: {evaluation_results['bias_analysis']['late_predictions_pct']:.1f}%

Sample Info:
• Count: {evaluation_results['sample_count']:,}
• Max Error: {basic_metrics['Max_Error']:.1f}
        """
        
        ax.text(0.05, 0.95, metrics_text.strip(), transform=ax.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Performance Metrics Summary', fontweight='bold')
        ax.axis('off')
        
        return evaluation_results
    
    def plot_fleet_health_dashboard(self, fleet_predictions: Dict, save_plot: bool = True) -> None:
        """
        Create fleet health dashboard visualization
        
        Args:
            fleet_predictions: Dictionary of fleet predictions
            save_plot: Whether to save the plot
        """
        if not fleet_predictions:
            print("No fleet predictions to visualize")
            return
        
        # Extract data
        aircraft_ids = list(fleet_predictions.keys())
        ruls = [pred['predicted_rul'] for pred in fleet_predictions.values() if pred['predicted_rul'] is not None]
        statuses = [pred['health_status'] for pred in fleet_predictions.values() if pred['predicted_rul'] is not None]
        confidences = [pred['confidence'] for pred in fleet_predictions.values() if pred['predicted_rul'] is not None]
        
        # Create dashboard
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Fleet Health Dashboard', fontsize=16, fontweight='bold')
        
        # 1. RUL Distribution
        axes[0, 0].hist(ruls, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].axvline(np.mean(ruls), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(ruls):.1f}')
        axes[0, 0].set_xlabel('Remaining Useful Life (cycles)')
        axes[0, 0].set_ylabel('Number of Aircraft')
        axes[0, 0].set_title('RUL Distribution Across Fleet')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Health Status Distribution
        status_counts = pd.Series(statuses).value_counts()
        colors = {'Critical': 'red', 'Warning': 'orange', 'Healthy': 'green', 'New': 'blue'}
        status_colors = [colors.get(status, 'gray') for status in status_counts.index]
        
        wedges, texts, autotexts = axes[0, 1].pie(status_counts.values, labels=status_counts.index, 
                                                  autopct='%1.1f%%', colors=status_colors, startangle=90)
        axes[0, 1].set_title('Health Status Distribution')
        
        # 3. Aircraft RUL Bar Chart
        aircraft_ruls = [(aid, pred['predicted_rul']) for aid, pred in fleet_predictions.items() 
                        if pred['predicted_rul'] is not None]
        aircraft_ruls.sort(key=lambda x: x[1])  # Sort by RUL
        
        if len(aircraft_ruls) <= 20:  # Show all if ≤20 aircraft
            aircraft_ids_plot = [x[0] for x in aircraft_ruls]
            ruls_plot = [x[1] for x in aircraft_ruls]
        else:  # Show top and bottom 10
            aircraft_ids_plot = [x[0] for x in aircraft_ruls[:10]] + [x[0] for x in aircraft_ruls[-10:]]
            ruls_plot = [x[1] for x in aircraft_ruls[:10]] + [x[1] for x in aircraft_ruls[-10:]]
        
        bar_colors = ['red' if rul <= 30 else 'orange' if rul <= 80 else 'green' for rul in ruls_plot]
        axes[1, 0].barh(range(len(aircraft_ids_plot)), ruls_plot, color=bar_colors, alpha=0.7)
        axes[1, 0].set_yticks(range(len(aircraft_ids_plot)))
        axes[1, 0].set_yticklabels(aircraft_ids_plot, fontsize=8)
        axes[1, 0].set_xlabel('Remaining Useful Life (cycles)')
        axes[1, 0].set_title('Aircraft RUL Rankings')
        axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        # 4. Confidence vs RUL Scatter
        axes[1, 1].scatter(ruls, confidences, alpha=0.7, s=50, c=ruls, cmap='RdYlGn', edgecolors='black')
        axes[1, 1].set_xlabel('Remaining Useful Life (cycles)')
        axes[1, 1].set_ylabel('Prediction Confidence')
        axes[1, 1].set_title('Prediction Confidence vs RUL')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add colorbar for RUL
        cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
        cbar.set_label('RUL (cycles)')
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = self.output_dir / 'fleet_health_dashboard.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📊 Fleet dashboard saved to {plot_path}")
        
        plt.show()
    
    def plot_maintenance_schedule(self, maintenance_schedule: pd.DataFrame, save_plot: bool = True) -> None:
        """
        Visualize maintenance schedule
        
        Args:
            maintenance_schedule: DataFrame with maintenance schedule
            save_plot: Whether to save the plot
        """
        if maintenance_schedule.empty:
            print("No maintenance schedule to visualize")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Maintenance Schedule Analysis', fontsize=16, fontweight='bold')
        
        # 1. Priority Distribution
        priority_counts = maintenance_schedule['priority'].value_counts()
        colors = {'High': 'red', 'Medium': 'orange', 'Low': 'yellow'}
        priority_colors = [colors.get(priority, 'gray') for priority in priority_counts.index]
        
        axes[0].pie(priority_counts.values, labels=priority_counts.index, autopct='%1.1f%%', 
                   colors=priority_colors, startangle=90)
        axes[0].set_title('Maintenance Priority Distribution')
        
        # 2. Timeline
        schedule_sorted = maintenance_schedule.sort_values('suggested_start_date')
        
        # Create timeline plot
        y_positions = range(len(schedule_sorted))
        start_dates = pd.to_datetime(schedule_sorted['suggested_start_date'])
        end_dates = pd.to_datetime(schedule_sorted['suggested_end_date'])
        
        # Plot maintenance periods as horizontal bars
        for i, (start, end, priority) in enumerate(zip(start_dates, end_dates, schedule_sorted['priority'])):
            color = colors.get(priority, 'gray')
            axes[1].barh(i, (end - start).days, left=start, color=color, alpha=0.7, height=0.6)
        
        axes[1].set_yticks(y_positions)
        axes[1].set_yticklabels(schedule_sorted['aircraft_id'], fontsize=8)
        axes[1].set_xlabel('Date')
        axes[1].set_title('Maintenance Timeline')
        axes[1].grid(True, alpha=0.3, axis='x')
        
        # Format x-axis dates
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = self.output_dir / 'maintenance_schedule.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📅 Maintenance schedule plot saved to {plot_path}")
        
        plt.show()
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, save_plot: bool = True) -> None:
        """
        Create model comparison visualization
        
        Args:
            comparison_df: DataFrame with model comparison results
            save_plot: Whether to save the plot
        """
        if comparison_df.empty:
            print("No model comparison data to visualize")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        models = comparison_df['Model']
        
        # 1. RMSE Comparison
        axes[0, 0].bar(models, comparison_df['RMSE'], alpha=0.7, color='skyblue')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].set_title('Root Mean Square Error')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 2. R² Score Comparison
        axes[0, 1].bar(models, comparison_df['R2_Score'], alpha=0.7, color='lightgreen')
        axes[0, 1].set_ylabel('R² Score')
        axes[0, 1].set_title('Coefficient of Determination')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 3. NASA Score Comparison
        axes[1, 0].bar(models, comparison_df['NASA_Score'], alpha=0.7, color='salmon')
        axes[1, 0].set_ylabel('NASA Score')
        axes[1, 0].set_title('NASA Asymmetric Score (Lower is Better)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. Prediction Bias Comparison
        width = 0.35
        x_pos = np.arange(len(models))
        
        axes[1, 1].bar(x_pos - width/2, comparison_df['Early_Pred_Pct'], width, 
                      label='Early Predictions', alpha=0.7, color='blue')
        axes[1, 1].bar(x_pos + width/2, comparison_df['Late_Pred_Pct'], width, 
                      label='Late Predictions', alpha=0.7, color='red')
        
        axes[1, 1].set_ylabel('Percentage (%)')
        axes[1, 1].set_title('Prediction Bias Distribution')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(models, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = self.output_dir / 'model_comparison.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📊 Model comparison plot saved to {plot_path}")
        
        plt.show()
    
    def create_summary_dashboard(self, evaluation_results: Dict, fleet_results: Dict, 
                               save_plot: bool = True) -> None:
        """
        Create comprehensive summary dashboard
        
        Args:
            evaluation_results: Model evaluation results
            fleet_results: Fleet optimization results
            save_plot: Whether to save the plot
        """
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        fig.suptitle('Predictive Maintenance System - Executive Summary', fontsize=20, fontweight='bold')
        
        # Extract data
        val_metrics = evaluation_results.get('validation', {}).get('basic_metrics', {})
        health_summary = fleet_results.get('health_summary', {})
        maintenance_costs = fleet_results.get('maintenance_costs', {})
        
        # 1. Key Performance Indicators (Top Row, Spans 4 columns)
        ax_kpi = fig.add_subplot(gs[0, :])
        kpi_text = f"""
KEY PERFORMANCE INDICATORS

Model Performance:                    Fleet Health:                      Economic Impact:
• RMSE: {val_metrics.get('RMSE', 0):.1f} cycles              • Total Aircraft: {health_summary.get('total_aircraft', 0)}           • Maintenance Cost: ₹{maintenance_costs.get('total_cost', 0):,.0f}
• R² Score: {val_metrics.get('R2_Score', 0):.3f}              • Critical Status: {health_summary.get('critical_aircraft', 0)}           • Cost per Aircraft: ₹{maintenance_costs.get('avg_cost_per_aircraft', 0):,.0f}
• NASA Score: {evaluation_results.get('validation', {}).get('nasa_score', 0):.4f}             • Average RUL: {health_summary.get('avg_rul', 0):.1f} cycles      • Maintenance Days: {maintenance_costs.get('maintenance_days_total', 0)}
        """
        
        ax_kpi.text(0.5, 0.5, kpi_text.strip(), transform=ax_kpi.transAxes,
                   fontsize=14, ha='center', va='center', fontfamily='monospace',
                   bbox=dict(boxstyle='round,pad=1', facecolor='lightblue', alpha=0.3))
        ax_kpi.axis('off')
        
        # 2. Model Performance (2nd row, left 2 columns)
        ax_perf = fig.add_subplot(gs[1, :2])
        if 'predictions' in evaluation_results:
            y_true = evaluation_results['predictions']['y_val_true']
            y_pred = evaluation_results['predictions']['y_val_pred']
            
            ax_perf.scatter(y_true, y_pred, alpha=0.6, s=30)
            min_val, max_val = y_true.min(), y_true.max()
            ax_perf.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            ax_perf.set_xlabel('True RUL')
            ax_perf.set_ylabel('Predicted RUL')
            ax_perf.set_title('Model Prediction Accuracy')
            ax_perf.grid(True, alpha=0.3)
        
        # 3. Fleet Health Status (2nd row, right 2 columns)
        ax_fleet = fig.add_subplot(gs[1, 2:])
        if health_summary.get('status_counts'):
            status_counts = health_summary['status_counts']
            colors = {'Critical': 'red', 'Warning': 'orange', 'Healthy': 'green', 'New': 'blue'}
            status_colors = [colors.get(status, 'gray') for status in status_counts.keys()]
            
            wedges, texts, autotexts = ax_fleet.pie(status_counts.values(), labels=status_counts.keys(),
                                                   autopct='%1.1f%%', colors=status_colors, startangle=90)
            ax_fleet.set_title('Fleet Health Distribution')
        
        # 4. Cost Analysis (3rd row, spans all columns)
        ax_cost = fig.add_subplot(gs[2, :])
        
        cost_breakdown_text = f"""
MAINTENANCE COST ANALYSIS & RECOMMENDATIONS

Current Status:                                          Optimization Benefits:
• {maintenance_costs.get('aircraft_count', 0)} aircraft require immediate attention    • Proactive maintenance scheduling reduces emergency costs by ~40%
• Total estimated cost: ₹{maintenance_costs.get('total_cost', 0):,.0f}                • Early detection prevents catastrophic failures
• Average {maintenance_costs.get('maintenance_days_total', 0)} maintenance days needed                 • Improved fleet availability and reduced downtime

Next Steps: Prioritize critical aircraft, schedule maintenance windows, monitor RUL trends
        """
        
        ax_cost.text(0.5, 0.5, cost_breakdown_text.strip(), transform=ax_cost.transAxes,
                    fontsize=12, ha='center', va='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=1', facecolor='lightyellow', alpha=0.8))
        ax_cost.axis('off')
        
        if save_plot:
            plot_path = self.output_dir / 'executive_summary_dashboard.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📊 Executive summary dashboard saved to {plot_path}")
        
        plt.show()