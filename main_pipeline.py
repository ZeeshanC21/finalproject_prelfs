"""
Main Pipeline Orchestrator

This is the main entry point that orchestrates the entire RUL prediction
and fleet optimization pipeline using the modular components.

Updated to support the 4 priority models optimized for NASA C-MAPSS:
- GRU_LSTM (Novel contribution)
- ResNet_LSTM (Maximum accuracy)
- Multi_Branch_CNN_LSTM (Multi-sensor fusion)
- LSTM_Autoencoder (Anomaly detection + RUL)
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import warnings
from pathlib import Path
from typing import Dict, List, Optional
import warnings

# Add src to path for imports
sys.path.append('src')

# Import modular components
from src.data.loader import CMAPSSDataLoader
from src.data.preprocessor import CMAPSSPreprocessor
from src.models.final_models_architectures import ModelBuilder
from src.models.losses import LossSelector
from src.models.final_models_training import EnhancedModelTrainer, EnhancedModelCompiler
from src.optimization.fleet_manager import FleetOptimizationSystem
from src.evaluation.metrics import ComprehensiveEvaluator
from src.evaluation.visualization import ResultsVisualizer

# Suppress warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)


class PredictiveMaintenancePipeline:
    """Main pipeline class that orchestrates all components"""
    
    def __init__(self, data_path: str = 'data', output_dir: str = 'outputs', enable_logs: bool = False):
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.enable_logs = enable_logs  # ✅ Set this FIRST
        
        # Create output directories
        self._create_directories()  # ✅ Now this can access self.enable_logs
        
        # Initialize components with enhanced versions
        self.data_loader = CMAPSSDataLoader(data_path)
        self.preprocessor = CMAPSSPreprocessor()
        self.model_builder = ModelBuilder()
        self.model_compiler = EnhancedModelCompiler()
        
        # Initialize trainer with conditional logs directory
        logs_dir = str(self.output_dir / 'logs') if self.enable_logs else None
        self.trainer = EnhancedModelTrainer(
            str(self.output_dir / 'models'), 
            logs_dir
        )
        self.evaluator = ComprehensiveEvaluator()
        self.visualizer = ResultsVisualizer(str(self.output_dir / 'plots'))
        
        # Pipeline state
        self.train_data = None
        self.test_data = None
        self.rul_truth = None
        self.model = None
        self.training_history = None
        self.training_callbacks = None
        self.preprocessing_artifacts = None
        self.current_architecture = None
    # Remove duplicate: self.enable_logs=enable_logs  # ❌ Delete this line  
    def _create_directories(self):
        """Create necessary output directories"""
        directories = ['models', 'plots', 'reports', 'artifacts']
        if self.enable_logs:
            directories.append('logs')
        
        for dir_name in directories:
            (self.output_dir / dir_name).mkdir(parents=True, exist_ok=True)
    
    def load_data(self, dataset: str = 'FD001') -> bool:
        """Load NASA C-MAPSS dataset"""
        print(f"\n{'='*80}")
        print(f"STEP 1: Loading {dataset} dataset...")
        print(f"{'='*80}")
        
        self.train_data, self.test_data, self.rul_truth = self.data_loader.load_dataset(dataset)
        
        if self.train_data is not None:
            print(f"✅ Successfully loaded {dataset} dataset")
            print(f"   • Training samples: {len(self.train_data):,}")
            print(f"   • Test samples: {len(self.test_data):,}")
            print(f"   • Unique engines: {self.train_data['engine_id'].nunique()}")
            return True
        else:
            print(f"❌ Failed to load {dataset} dataset")
            return False
    
    def preprocess_data(self, sequence_length: int = 50, overlap: float = 0.5) -> bool:
        """Preprocess data with sequence generation"""
        print(f"\n{'='*80}")
        print(f"STEP 2: Preprocessing data...")
        print(f"{'='*80}")
        
        if self.train_data is None:
            print("❌ No training data loaded. Call load_data() first.")
            return False
        
        try:
            # Preprocess training data
            self.X_train, self.y_train, self.engine_ids_train, self.cycles_train, self.feature_columns = \
                self.preprocessor.preprocess_training_data(
                    self.train_data, sequence_length, overlap
                )
            
            # Split training data into train/validation
            self._split_train_validation()
            
            # Save preprocessing artifacts
            self.preprocessing_artifacts = self.preprocessor.get_preprocessing_artifacts()
            self._save_preprocessing_artifacts()
            
            print(f"✅ Data preprocessing completed successfully")
            print(f"   • Sequence length: {sequence_length}")
            print(f"   • Total sequences: {len(self.X_train):,}")
            print(f"   • Feature dimensions: {self.X_train.shape[2]}")
            return True
            
        except Exception as e:
            print(f"❌ Preprocessing failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def _split_train_validation(self, val_split: float = 0.2):
        """Split data into training and validation sets by engine"""
        unique_engines = np.unique(self.engine_ids_train)
        np.random.shuffle(unique_engines)
        
        split_idx = int((1 - val_split) * len(unique_engines))
        train_engines = unique_engines[:split_idx]
        val_engines = unique_engines[split_idx:]
        
        # Create masks
        train_mask = np.isin(self.engine_ids_train, train_engines)
        val_mask = np.isin(self.engine_ids_train, val_engines)
        
        # Split data
        self.X_train_split = self.X_train[train_mask]
        self.y_train_split = self.y_train[train_mask]
        self.X_val = self.X_train[val_mask]
        self.y_val = self.y_train[val_mask]
        
        print(f"   • Train-validation split: {len(self.X_train_split):,} train, {len(self.X_val):,} validation")
    
    def build_and_train_model(self, architecture: str = 'gru_lstm', 
                             epochs: int = 100, batch_size: int = None,
                             learning_rate: float = None, loss_type: str = 'mse',
                             use_tensorboard: bool = None, track_gradients: bool = None) -> bool:
        """Build and train model with architecture-specific optimizations"""
        print(f"\n{'='*80}")
        print(f"STEP 3: Building and training {architecture.upper()} model...")
        print(f"{'='*80}")

        # Auto-disable tensorboard if logs are disabled
        if use_tensorboard is None:
            use_tensorboard = self.enable_logs
        
        if not hasattr(self, 'X_train_split'):
            print("❌ No preprocessed data available. Call preprocess_data() first.")
            return False
        
        try:
            # Build model
            input_shape = (self.X_train_split.shape[1], self.X_train_split.shape[2])
            self.model = self.model_builder.build_model(architecture, input_shape)
            self.current_architecture = architecture
            
            # Compile model with architecture-specific settings
            self.model = self.model_compiler.compile_model(
                self.model, 
                architecture_type=architecture,
                learning_rate=learning_rate, 
                loss_type=loss_type
            )
            
            # Auto-enable gradient tracking for priority models
            if track_gradients is None:
                track_gradients = architecture in self.model_builder.PRIORITY_ARCHITECTURES
            
            # Train model with enhanced trainer
            self.training_history, self.training_callbacks = self.trainer.train_model(
                self.model, 
                self.X_train_split, self.y_train_split,
                self.X_val, self.y_val, 
                architecture_type=architecture,
                epochs=epochs, 
                batch_size=batch_size,
                model_name=f'{architecture}_rul_model',
                use_tensorboard=use_tensorboard,
                track_gradients=track_gradients
            )
            
            print(f"✅ Model training completed successfully")
            return True
            
        except Exception as e:
            print(f"❌ Model training failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate_model(self, generate_plots: bool = True) -> Dict:
        """Evaluate model with comprehensive metrics"""
        print(f"\n{'='*80}")
        print(f"STEP 4: Evaluating model...")
        print(f"{'='*80}")
        
        if self.model is None:
            print("❌ No trained model available. Call build_and_train_model() first.")
            return {}
        
        try:
            # Make predictions
            y_pred_train = self.model.predict(self.X_train_split, verbose=0).flatten()
            y_pred_val = self.model.predict(self.X_val, verbose=0).flatten()
            
            # Evaluate training performance
            train_evaluation = self.evaluator.evaluate_model(
                self.y_train_split, y_pred_train, "Training"
            )
            
            # Evaluate validation performance
            val_evaluation = self.evaluator.evaluate_model(
                self.y_val, y_pred_val, "Validation"
            )
            
            # Print summaries
            print("\n📊 Training Performance:")
            print(self.evaluator.generate_evaluation_summary(train_evaluation))
            
            print("\n📊 Validation Performance:")
            print(self.evaluator.generate_evaluation_summary(val_evaluation))
            
            # Generate plots if requested
            if generate_plots:
                print("\n📈 Generating visualization plots...")
                self.visualizer.plot_comprehensive_results(
                    self.y_val, y_pred_val, self.training_history,
                    title=f"RUL Prediction - {self.current_architecture.upper()}"
                )
                print(f"   ✅ Plots saved to {self.output_dir}/plots/")
            
            # Get enhanced training summary
            training_summary = {}
            if self.training_callbacks:
                training_summary = self.trainer.get_enhanced_training_summary(
                    self.training_history, self.training_callbacks, self.current_architecture
                )
            
            evaluation_results = {
                'architecture': self.current_architecture,
                'training': train_evaluation,
                'validation': val_evaluation,
                'training_summary': training_summary,
                'predictions': {
                    'y_train_true': self.y_train_split,
                    'y_train_pred': y_pred_train,
                    'y_val_true': self.y_val,
                    'y_val_pred': y_pred_val
                }
            }
            
            return evaluation_results
            
        except Exception as e:
            print(f"❌ Model evaluation failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return {}
    
    def run_priority_models_comparison(self, quick_mode: bool = False) -> Dict:
        """Run comprehensive comparison of the 4 priority models"""
        print(f"\n{'='*80}")
        print(f"PRIORITY MODELS COMPARISON")
        print(f"{'='*80}")
        
        if not hasattr(self, 'X_train_split'):
            print("❌ No preprocessed data available. Call preprocess_data() first.")
            return {}
        
        try:
            # Create model builder functions for priority models
            input_shape = (self.X_train_split.shape[1], self.X_train_split.shape[2])
            
            model_builder_fns = {}
            for arch in self.model_builder.PRIORITY_ARCHITECTURES:
                model_builder_fns[arch] = lambda a=arch: self.model_builder.build_model(a, input_shape)
            
            # Run comparison using the trainer's comparison method
            comparison_results = self.trainer.compare_priority_models(
                model_builder_fns,
                self.X_train_split, self.y_train_split,
                self.X_val, self.y_val,
                quick_comparison=quick_mode
            )
            
            return comparison_results
            
        except Exception as e:
            print(f"❌ Priority models comparison failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return {}
    
    def run_fleet_optimization_demo(self, n_aircraft: int = 5) -> Dict:
        """Run fleet optimization demonstration"""
        print(f"\n{'='*80}")
        print(f"STEP 5: Running fleet optimization demo...")
        print(f"{'='*80}")
        
        if self.model is None or self.preprocessing_artifacts is None:
            print("❌ Missing trained model or preprocessing artifacts.")
            return {}
        
        try:
            # Initialize fleet optimization system
            fleet_optimizer = FleetOptimizationSystem(
                self.model,
                self.preprocessing_artifacts['scaler'],
                self.preprocessing_artifacts['selected_features']
            )
            
            # Create sample fleet data
            print(f"   Creating sample fleet with {n_aircraft} aircraft...")
            fleet_sensor_data = self._create_sample_fleet_data(n_aircraft)
            
            # Run fleet analysis
            fleet_results = fleet_optimizer.run_fleet_analysis(fleet_sensor_data)
            
            # Generate and display report
            fleet_report = fleet_optimizer.generate_fleet_report(fleet_results)
            print(fleet_report)
            
            # Save fleet report
            report_path = self.output_dir / 'reports' / 'fleet_analysis_report.txt'
            with open(report_path, 'w') as f:
                f.write(fleet_report)
            print(f"✅ Fleet report saved to {report_path}")
            
            return fleet_results
            
        except Exception as e:
            print(f"❌ Fleet optimization demo failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _create_sample_fleet_data(self, n_aircraft: int) -> Dict[str, pd.DataFrame]:
        """Create sample fleet data for demonstration"""
        fleet_data = {}
        
        # Use training engines as sample aircraft
        unique_engines = np.unique(self.train_data['engine_id'].unique())
        selected_engines = unique_engines[:n_aircraft]
        
        for i, engine_id in enumerate(selected_engines):
            # Get engine data
            engine_mask = self.train_data['engine_id'] == engine_id
            engine_data = self.train_data[engine_mask].copy()
            
            # Add some realistic noise to simulate real-time data
            sensor_cols = [col for col in engine_data.columns if col.startswith('sensor_')]
            for col in sensor_cols:
                noise = np.random.normal(0, 0.01 * engine_data[col].std(), len(engine_data))
                engine_data[col] += noise
            
            aircraft_id = f"Aircraft-{1000 + i}"
            fleet_data[aircraft_id] = engine_data
            
        return fleet_data
    
    def _save_preprocessing_artifacts(self):
        """Save preprocessing artifacts for later use"""
        artifacts_dir = self.output_dir / 'artifacts'
        
        joblib.dump(
            self.preprocessing_artifacts['scaler'], 
            artifacts_dir / 'feature_scaler.pkl'
        )
        joblib.dump(
            self.preprocessing_artifacts['selected_features'], 
            artifacts_dir / 'feature_columns.pkl'
        )
        joblib.dump(
            self.preprocessing_artifacts['sensor_stats'], 
            artifacts_dir / 'sensor_stats.pkl'
        )
        
        print(f"   ✅ Preprocessing artifacts saved to {artifacts_dir}")
    
    def save_model(self, model_name: str = None):
        """Save the trained model"""
        if self.model is None:
            print("❌ No trained model to save.")
            return False
        
        if model_name is None:
            model_name = f'{self.current_architecture}_best_model'
        
        model_path = self.output_dir / 'models' / f'{model_name}.h5'
        self.model.save(model_path)
        print(f"✅ Model saved to {model_path}")
        return True
    
    def save_training_artifacts(self, model_name: str = None):
        """Save comprehensive training artifacts"""
        if self.training_history is None or self.training_callbacks is None:
            print("❌ No training artifacts to save.")
            return
        
        if model_name is None:
            model_name = f'{self.current_architecture}_model'
        
        # Get enhanced training summary
        training_summary = self.trainer.get_enhanced_training_summary(
            self.training_history, self.training_callbacks, self.current_architecture
        )
        
        # Save all training artifacts
        self.trainer.save_training_artifacts(
            model_name, self.training_history, self.training_callbacks, training_summary
        )
    
    def generate_final_report(self, evaluation_results: Dict, 
                            fleet_results: Dict = None, 
                            priority_comparison: Dict = None) -> str:
        """Generate comprehensive final report"""
        
        val_metrics = evaluation_results.get('validation', {}).get('basic_metrics', {})
        training_summary = evaluation_results.get('training_summary', {})
        architecture = evaluation_results.get('architecture', 'Unknown')
        
        report = f"""
{'='*80}
PREDICTIVE MAINTENANCE PIPELINE - FINAL REPORT
{'='*80}
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

ARCHITECTURE: {architecture.upper()}
{'─'*80}

MODEL PERFORMANCE METRICS
{'─'*80}
Primary Metrics:
  • Validation RMSE: {val_metrics.get('RMSE', 0):.2f} cycles
  • Validation MAE: {val_metrics.get('MAE', 0):.2f} cycles
  • R² Score: {val_metrics.get('R2_Score', 0):.4f}
  • NASA Score: {evaluation_results.get('validation', {}).get('nasa_score', 0):.2f}

Accuracy Within Tolerance:
  • ±10 cycles: {training_summary.get('final_acc_within_10', 'N/A')}%
  • ±20 cycles: {training_summary.get('final_acc_within_20', 'N/A')}%
  • ±30 cycles: {training_summary.get('final_acc_within_30', 'N/A')}%

Prediction Bias:
  • Early Predictions: {training_summary.get('final_early_predictions_pct', 'N/A')}%
  • Late Predictions: {training_summary.get('final_late_predictions_pct', 'N/A')}%
  • Mean Error: {training_summary.get('final_mean_error', 'N/A')} cycles
  • Std Error: {training_summary.get('final_std_error', 'N/A')} cycles

{'─'*80}
TRAINING DETAILS
{'─'*80}
  • Total Epochs: {training_summary.get('total_epochs', 'N/A')}
  • Best Epoch: {training_summary.get('best_epoch', 'N/A')}
  • Convergence Epoch: {training_summary.get('convergence_epoch', 'N/A')}
  • Early Stopped: {training_summary.get('early_stopped', 'N/A')}
  • Training Time: {training_summary.get('total_training_time', 0):.2f} seconds
  • Average Epoch Time: {training_summary.get('avg_epoch_time', 0):.2f} seconds
  • Model Parameters: {training_summary.get('model_params', 0):,}

Advanced Metrics:
  • Final R² Score: {training_summary.get('final_r2', 'N/A')}
  • Pearson Correlation: {training_summary.get('final_pearson_corr', 'N/A')}
  • MASE: {training_summary.get('final_mase', 'N/A')}
  • Max Error: {training_summary.get('final_max_error', 'N/A')} cycles
  • Median AE: {training_summary.get('final_median_ae', 'N/A')} cycles
"""

        # Add fleet analysis if available
        if fleet_results:
            report += f"""
{'─'*80}
FLEET ANALYSIS
{'─'*80}
  • Aircraft Analyzed: {fleet_results.get('health_summary', {}).get('total_aircraft', 0)}
  • Critical Status: {fleet_results.get('health_summary', {}).get('critical_aircraft', 0)}
  • Warning Status: {fleet_results.get('health_summary', {}).get('warning_aircraft', 0)}
  • Healthy Aircraft: {fleet_results.get('health_summary', {}).get('healthy_aircraft', 0)}
  • Total Maintenance Cost: ${fleet_results.get('maintenance_costs', {}).get('total_cost', 0):,.0f}
"""

        # Add priority comparison summary if available
        if priority_comparison:
            successful = {k: v for k, v in priority_comparison.items() if 'error' not in v}
            if successful:
                best_model = min(successful.items(), key=lambda x: x[1]['best_val_loss'])
                report += f"""
{'─'*80}
PRIORITY MODELS COMPARISON
{'─'*80}
  • Models Evaluated: {len(successful)}/{len(priority_comparison)}
  • Best Model: {best_model[0].upper()}
  • Best Val Loss: {best_model[1]['best_val_loss']:.6f}
  • Best NASA Score: {best_model[1].get('final_nasa_score', 'N/A')}
  • Best R² Score: {best_model[1].get('final_r2', 'N/A')}
"""

        report += f"""
{'─'*80}
OUTPUT FILES
{'─'*80}
  • Models: {self.output_dir}/models/
  • Plots: {self.output_dir}/plots/
  • Reports: {self.output_dir}/reports/
  • Artifacts: {self.output_dir}/artifacts/
"""

        if self.enable_logs:
            report += f"  • Logs: {self.output_dir}/logs/\n"
            report += f"  • TensorBoard: tensorboard --logdir={self.output_dir}/logs/\n"
        
        report += f"""
{'='*80}
PIPELINE STATUS: ✅ COMPLETED SUCCESSFULLY
{'='*80}
"""
        
        # Save final report
        report_path = self.output_dir / 'reports' / f'final_report_{self.current_architecture}.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✅ Final report saved to {report_path}")
        
        return report
    
    def run_complete_pipeline(self, dataset: str = 'FD002', 
                            architecture: str = 'gru_lstm',
                            sequence_length: int = 50,
                            epochs: int = 100,
                            n_fleet_aircraft: int = 5,
                            run_priority_comparison: bool = False,
                            save_artifacts: bool = True) -> Dict:
        """Run complete predictive maintenance pipeline"""
        
        print(f"\n{'='*80}")
        print(f"ENHANCED PREDICTIVE MAINTENANCE PIPELINE")
        print(f"{'='*80}")
        print(f"Dataset: {dataset}")
        print(f"Architecture: {architecture.upper()}")
        print(f"Priority Model: {'✓' if architecture in self.model_builder.PRIORITY_ARCHITECTURES else '✗'}")
        print(f"{'='*80}\n")
        
        results = {}
        
        # Step 1: Load data
        if not self.load_data(dataset):
            return results
        
        # Step 2: Preprocess data
        if not self.preprocess_data(sequence_length):
            return results
        
        # Step 3: Build and train model
        if not self.build_and_train_model(architecture, epochs):
            return results
        
        # Step 4: Evaluate model
        evaluation_results = self.evaluate_model()
        if not evaluation_results:
            return results
        results['evaluation'] = evaluation_results
        
        # Step 5: Priority models comparison (optional)
        priority_comparison = None
        if run_priority_comparison:
            print(f"\n{'─'*80}")
            print("Running priority models comparison...")
            print(f"{'─'*80}")
            priority_comparison = self.run_priority_models_comparison(quick_mode=False)
            results['priority_comparison'] = priority_comparison
        
        # Step 6: Fleet optimization demo
        fleet_results = self.run_fleet_optimization_demo(n_fleet_aircraft)
        results['fleet_optimization'] = fleet_results
        
        # Step 7: Save model and artifacts
        if save_artifacts:
            self.save_model()
            self.save_training_artifacts()
        
        # Step 8: Generate final report
        final_report = self.generate_final_report(
            evaluation_results, fleet_results, priority_comparison
        )
        print(final_report)
        
        results['final_report'] = final_report
        results['pipeline_completed'] = True
        
        print(f"\n{'='*80}")
        print(f"✅ PIPELINE COMPLETED SUCCESSFULLY")
        print(f"{'='*80}\n")
        
        return results


def main():
    """
    Main execution function with priority models focus
    """
    
    # Enhanced configuration for priority models
    config = {
        'data_path': 'data',
        'datasets': ['FD001','FD002','FD003','FD004'],  # Start with FD002, then expand to others
        
        # PRIORITY MODELS (Optimized for C-MAPSS)
        'priority_architectures': [
            'gru_lstm',           # ⭐ Novel contribution (your research)
            'resnet_lstm',        # ⭐ Maximum accuracy
            'multi_branch',       # ⭐ Multi-sensor fusion
            'lstm_autoencoder',   # ⭐ Anomaly detection + RUL
        ],
        
        # BASELINE MODELS (For comparison)
        'baseline_architectures': [
            'advanced',           # Advanced CNN-LSTM baseline
            'standard',           # Standard CNN-LSTM
            'transformer',        # Transformer baseline
            'ensemble',           # Ensemble baseline
        ],
        
        'sequence_length': 50,
        'epochs': 120,  # Increased for priority models
        'n_fleet_aircraft': 5,
        'run_priority_comparison': True,  # Enable priority models comparison
        'save_artifacts': True
    }
    
    print(f"\n{'='*80}")
    print("PREDICTIVE MAINTENANCE PIPELINE - PRIORITY MODELS EVALUATION")
    print(f"{'='*80}")
    print(f"\n🎯 PRIORITY MODELS (Optimized for NASA C-MAPSS):")
    for arch in config['priority_architectures']:
        print(f"   ⭐ {arch.upper()}")
    print(f"\n📊 BASELINE MODELS (For comparison):")
    for arch in config['baseline_architectures']:
        print(f"   • {arch.upper()}")
    print(f"\n{'='*80}\n")
    
    all_results = {}
    
    # Experiment modes
    PRIORITY_ONLY = True  # Set to True to run only priority models
    
    if PRIORITY_ONLY:
        architectures_to_test = config['priority_architectures']
        print("🎯 Running PRIORITY MODELS ONLY\n")
    else:
        architectures_to_test = config['priority_architectures'] + config['baseline_architectures']
        print("📊 Running ALL MODELS (Priority + Baseline)\n")

    for dataset in config['datasets']:
        print(f"\n{'='*80}")
        print(f"DATASET: {dataset}")
        print(f"{'='*80}")
        
        dataset_results = {}
        
        for idx, arch in enumerate(architectures_to_test, 1):
            is_priority = arch in config['priority_architectures']
            status = "⭐ PRIORITY" if is_priority else "📊 BASELINE"
            
            print(f"\n{'─'*80}")
            print(f"[{idx}/{len(architectures_to_test)}] {status}: {arch.upper()}")
            print(f"{'─'*80}")
            
            # Create separate output directory for each dataset+architecture
            output_dir = f'outputs/{dataset}/{arch}'
            
            pipeline = PredictiveMaintenancePipeline(
                data_path=config['data_path'],
                output_dir=output_dir,
                enable_logs=False
            )
            
            try:
                results = pipeline.run_complete_pipeline(
                    dataset=dataset,
                    architecture=arch,
                    sequence_length=config['sequence_length'],
                    epochs=config['epochs'],
                    n_fleet_aircraft=config['n_fleet_aircraft'],
                    run_priority_comparison=False,  # Run separately for each
                    save_artifacts=config['save_artifacts']
                )
                
                dataset_results[arch] = results
                
                # Print quick summary
                if results.get('pipeline_completed'):
                    val_metrics = results['evaluation']['validation']['basic_metrics']
                    training_summary = results['evaluation']['training_summary']
                    
                    print(f"\n✅ {arch.upper()} COMPLETED:")
                    print(f"   • Val RMSE: {val_metrics['RMSE']:.2f}")
                    print(f"   • R² Score: {val_metrics['R2_Score']:.4f}")
                    print(f"   • NASA Score: {results['evaluation']['validation']['nasa_score']:.2f}")
                    print(f"   • Training Time: {training_summary.get('total_training_time', 0):.1f}s")
                    print(f"   • Parameters: {training_summary.get('model_params', 0):,}")
                
            except Exception as e:
                print(f"\n❌ {arch.upper()} FAILED: {str(e)}")
                import traceback
                traceback.print_exc()
                dataset_results[arch] = {'error': str(e), 'pipeline_completed': False}
        
        all_results[dataset] = dataset_results

        # Enhanced comparison summary for this dataset
        print(f"\n{'='*80}")
        print(f"COMPREHENSIVE COMPARISON SUMMARY - {dataset}")
        print(f"{'='*80}")
        
        # Prepare comparison data
        comparison_data = []
        for arch, res in dataset_results.items():
            is_priority = arch in config['priority_architectures']
            
            if res.get('pipeline_completed'):
                val_metrics = res['evaluation']['validation']['basic_metrics']
                nasa_score = res['evaluation']['validation']['nasa_score']
                training_summary = res['evaluation']['training_summary']
                
                comparison_data.append({
                    "Status": "⭐" if is_priority else "📊",
                    "Architecture": arch,
                    "RMSE": val_metrics['RMSE'],
                    "MAE": val_metrics['MAE'],
                    "R²": val_metrics['R2_Score'],
                    "NASA Score": nasa_score,
                    "Acc±10": training_summary.get('final_acc_within_10', 'N/A'),
                    "Acc±20": training_summary.get('final_acc_within_20', 'N/A'),
                    "R² Final": training_summary.get('final_r2', 'N/A'),
                    "Pearson": training_summary.get('final_pearson_corr', 'N/A'),
                    "Training Time": training_summary.get('total_training_time', 0),
                    "Best Epoch": training_summary.get('best_epoch', 'N/A'),
                    "Converged": training_summary.get('convergence_epoch', 'N/A'),
                    "Parameters": training_summary.get('model_params', 0)
                })
            else:
                comparison_data.append({
                    "Status": "⭐" if is_priority else "📊",
                    "Architecture": arch,
                    "RMSE": None,
                    "MAE": None,
                    "R²": None,
                    "NASA Score": None,
                    "Acc±10": "Failed",
                    "Acc±20": "Failed",
                    "R² Final": "Failed",
                    "Pearson": "Failed",
                    "Training Time": None,
                    "Best Epoch": "Failed",
                    "Converged": "Failed",
                    "Parameters": None
                })
        
        # Create comparison DataFrame
        df_comparison = pd.DataFrame(comparison_data)
        
        # Sort by priority status and RMSE
        df_comparison['sort_priority'] = df_comparison['Status'].apply(lambda x: 0 if x == "⭐" else 1)
        df_comparison = df_comparison.sort_values(['sort_priority', 'RMSE'])
        df_comparison = df_comparison.drop('sort_priority', axis=1)
        
        # Format numeric columns
        numeric_cols = ["RMSE", "MAE", "R²", "NASA Score", "Training Time"]
        for col in numeric_cols:
            if col in df_comparison.columns:
                df_comparison[col] = df_comparison[col].apply(
                    lambda x: f"{x:.3f}" if isinstance(x, (int, float)) and not pd.isna(x) else str(x)
                )
        
        # Format percentage columns
        pct_cols = ["Acc±10", "Acc±20"]
        for col in pct_cols:
            if col in df_comparison.columns:
                df_comparison[col] = df_comparison[col].apply(
                    lambda x: f"{float(x):.1f}%" if isinstance(x, (int, float)) else str(x)
                )
        
        # Format R² Final and Pearson
        for col in ["R² Final", "Pearson"]:
            if col in df_comparison.columns:
                df_comparison[col] = df_comparison[col].apply(
                    lambda x: f"{float(x):.4f}" if isinstance(x, (int, float)) else str(x)
                )
        
        # Format Parameters
        if "Parameters" in df_comparison.columns:
            df_comparison["Parameters"] = df_comparison["Parameters"].apply(
                lambda x: f"{int(x):,}" if isinstance(x, (int, float)) and not pd.isna(x) else str(x)
            )
        
        # Display comparison table
        print(f"\n{df_comparison.to_string(index=False)}")
        
        # Find and highlight best performers
        successful_results = df_comparison[df_comparison['RMSE'] != 'None'].copy()
        
        if not successful_results.empty:
            # Convert RMSE back to numeric for comparison
            successful_results['RMSE_numeric'] = pd.to_numeric(
                successful_results['RMSE'], errors='coerce'
            )
            
            print(f"\n{'─'*80}")
            print("🏆 BEST PERFORMERS")
            print(f"{'─'*80}")
            
            # Overall best
            best_idx = successful_results['RMSE_numeric'].idxmin()
            best = successful_results.loc[best_idx]
            
            print(f"\n🥇 BEST OVERALL: {best['Architecture'].upper()}")
            print(f"   • RMSE: {best['RMSE']}")
            print(f"   • R² Score: {best['R²']}")
            print(f"   • NASA Score: {best['NASA Score']}")
            print(f"   • Accuracy ±10: {best['Acc±10']}")
            print(f"   • Pearson Corr: {best['Pearson']}")
            print(f"   • Training Time: {best['Training Time']}s")
            print(f"   • Converged: Epoch {best['Converged']}")
            
            # Best priority model
            priority_results = successful_results[successful_results['Status'] == '⭐']
            if not priority_results.empty:
                best_priority_idx = priority_results['RMSE_numeric'].idxmin()
                best_priority = priority_results.loc[best_priority_idx]
                
                print(f"\n⭐ BEST PRIORITY MODEL: {best_priority['Architecture'].upper()}")
                print(f"   • RMSE: {best_priority['RMSE']}")
                print(f"   • R² Score: {best_priority['R²']}")
                print(f"   • NASA Score: {best_priority['NASA Score']}")
                print(f"   • Accuracy ±10: {best_priority['Acc±10']}")
                print(f"   • Parameters: {best_priority['Parameters']}")
            
            # Fastest training
            successful_results['Training_numeric'] = pd.to_numeric(
                successful_results['Training Time'], errors='coerce'
            )
            fastest_idx = successful_results['Training_numeric'].idxmin()
            fastest = successful_results.loc[fastest_idx]
            
            print(f"\n⚡ FASTEST TRAINING: {fastest['Architecture'].upper()}")
            print(f"   • Training Time: {fastest['Training Time']}s")
            print(f"   • RMSE: {fastest['RMSE']}")
            print(f"   • Parameters: {fastest['Parameters']}")
            
            # Best efficiency (performance/time ratio)
            successful_results['efficiency'] = (
                1 / (successful_results['RMSE_numeric'] * successful_results['Training_numeric'])
            )
            most_efficient_idx = successful_results['efficiency'].idxmax()
            most_efficient = successful_results.loc[most_efficient_idx]
            
            print(f"\n💡 MOST EFFICIENT: {most_efficient['Architecture'].upper()}")
            print(f"   • Efficiency Score: {successful_results.loc[most_efficient_idx, 'efficiency']:.6f}")
            print(f"   • RMSE: {most_efficient['RMSE']}")
            print(f"   • Training Time: {most_efficient['Training Time']}s")
        
        # Save comparison results
        os.makedirs('outputs', exist_ok=True)
        comparison_csv_path = f"outputs/comparison_summary_{dataset}.csv"
        df_comparison.to_csv(comparison_csv_path, index=False)
        print(f"\n✅ Comparison summary saved to {comparison_csv_path}")
        
        # Generate detailed comparison report
        _generate_detailed_comparison_report(dataset, dataset_results, config, df_comparison)
    
    # Final summary across all datasets
    print(f"\n{'='*80}")
    print("FINAL SUMMARY - ALL DATASETS")
    print(f"{'='*80}")
    print(f"\n✅ Completed experiments on {len(config['datasets'])} dataset(s)")
    print(f"✅ Tested {len(architectures_to_test)} architecture(s)")
    print(f"✅ Generated comprehensive reports and visualizations")
    
    print(f"\n📁 OUTPUT STRUCTURE:")
    print(f"   outputs/")
    for dataset in config['datasets']:
        print(f"   ├── {dataset}/")
        for arch in architectures_to_test[:3]:  # Show first 3 as examples
            print(f"   │   ├── {arch}/")
            print(f"   │   │   ├── models/")
            print(f"   │   │   ├── plots/")
            print(f"   │   │   ├── reports/")
            print(f"   │   │   ├── artifacts/")
            print(f"   │   │   └── logs/")
        if len(architectures_to_test) > 3:
            print(f"   │   ├── ... (and {len(architectures_to_test)-3} more)")
    
    print(f"\n📊 NEXT STEPS:")
    print(f"   1. Review comparison summaries in outputs/comparison_summary_*.csv")
    print(f"   2. Visualize results: tensorboard --logdir=outputs/[dataset]/[arch]/logs/")
    print(f"   3. Analyze individual reports in outputs/[dataset]/[arch]/reports/")
    print(f"   4. Use best model for deployment or further optimization")
    
    print(f"\n{'='*80}")
    print("✅ ALL EXPERIMENTS COMPLETED SUCCESSFULLY")
    print(f"{'='*80}\n")
    
    return all_results


def _generate_detailed_comparison_report(dataset: str, results: Dict, 
                                        config: Dict, df_comparison: pd.DataFrame):
    """Generate detailed comparison report with insights"""
    
    report_path = f"outputs/detailed_comparison_{dataset}.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"""
{'='*80}
DETAILED COMPARISON REPORT - {dataset}
{'='*80}
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*80}
EXPERIMENT CONFIGURATION
{'='*80}
• Dataset: {dataset}
• Sequence Length: {config['sequence_length']}
• Max Epochs: {config['epochs']}
• Priority Models: {len(config['priority_architectures'])}
• Baseline Models: {len(config.get('baseline_architectures', []))}

{'='*80}
COMPARISON TABLE
{'='*80}

{df_comparison.to_string(index=False)}

{'='*80}
DETAILED ANALYSIS
{'='*80}

""")
        
        # Analyze each successful model
        for arch, res in results.items():
            if res.get('pipeline_completed'):
                is_priority = arch in config['priority_architectures']
                status = "⭐ PRIORITY" if is_priority else "📊 BASELINE"
                
                val_metrics = res['evaluation']['validation']['basic_metrics']
                training_summary = res['evaluation']['training_summary']
                
                f.write(f"""
{status}: {arch.upper()}
{'─'*80}

Performance Metrics:
  • RMSE: {val_metrics['RMSE']:.4f} cycles
  • MAE: {val_metrics['MAE']:.4f} cycles
  • R² Score: {val_metrics['R2_Score']:.6f}
  • NASA Score: {res['evaluation']['validation']['nasa_score']:.4f}
  • MAPE: {val_metrics.get('MAPE', 'N/A')}%

Accuracy Analysis:
  • Accuracy ±10 cycles: {training_summary.get('final_acc_within_10', 'N/A')}%
  • Accuracy ±20 cycles: {training_summary.get('final_acc_within_20', 'N/A')}%
  • Accuracy ±30 cycles: {training_summary.get('final_acc_within_30', 'N/A')}%
  • Reliable Predictions: {training_summary.get('final_reliable_pred_pct', 'N/A')}%

Prediction Bias:
  • Mean Error: {training_summary.get('final_mean_error', 'N/A')} cycles
  • Std Error: {training_summary.get('final_std_error', 'N/A')} cycles
  • Early Predictions: {training_summary.get('final_early_predictions_pct', 'N/A')}%
  • Late Predictions: {training_summary.get('final_late_predictions_pct', 'N/A')}%
  • Early MAE: {training_summary.get('final_early_mae', 'N/A')} cycles
  • Late MAE: {training_summary.get('final_late_mae', 'N/A')} cycles

Training Performance:
  • Total Training Time: {training_summary.get('total_training_time', 0):.2f}s
  • Average Epoch Time: {training_summary.get('avg_epoch_time', 0):.2f}s
  • Best Epoch: {training_summary.get('best_epoch', 'N/A')}
  • Convergence Epoch: {training_summary.get('convergence_epoch', 'N/A')}
  • Model Parameters: {training_summary.get('model_params', 0):,}

Advanced Metrics:
  • Pearson Correlation: {training_summary.get('final_pearson_corr', 'N/A')}
  • MASE: {training_summary.get('final_mase', 'N/A')}
  • Max Error: {training_summary.get('final_max_error', 'N/A')} cycles
  • Median AE: {training_summary.get('final_median_ae', 'N/A')} cycles

""")
        
        f.write(f"""
{'='*80}
RECOMMENDATIONS
{'='*80}

""")
        
        # Generate recommendations based on results
        successful = {k: v for k, v in results.items() if v.get('pipeline_completed')}
        
        if successful:
            # Best for accuracy
            best_rmse = min(successful.items(), 
                          key=lambda x: x[1]['evaluation']['validation']['basic_metrics']['RMSE'])
            f.write(f"""
1. FOR MAXIMUM ACCURACY:
   → Model: {best_rmse[0].upper()}
   → RMSE: {best_rmse[1]['evaluation']['validation']['basic_metrics']['RMSE']:.4f}
   → Use Case: Safety-critical applications, regulatory compliance

""")
            
            # Best for speed
            best_speed = min(successful.items(),
                           key=lambda x: x[1]['evaluation']['training_summary'].get('total_training_time', float('inf')))
            f.write(f"""
2. FOR FASTEST DEPLOYMENT:
   → Model: {best_speed[0].upper()}
   → Training Time: {best_speed[1]['evaluation']['training_summary'].get('total_training_time', 0):.2f}s
   → Use Case: Real-time monitoring, edge deployment

""")
            
            # Best priority model for research
            priority_results = {k: v for k, v in successful.items() 
                              if k in config['priority_architectures']}
            if priority_results:
                best_priority = min(priority_results.items(),
                                  key=lambda x: x[1]['evaluation']['validation']['basic_metrics']['RMSE'])
                f.write(f"""
3. FOR RESEARCH PUBLICATION (Priority Model):
   → Model: {best_priority[0].upper()}
   → Novel Contribution: Optimized for NASA C-MAPSS dataset
   → RMSE: {best_priority[1]['evaluation']['validation']['basic_metrics']['RMSE']:.4f}
   → Use Case: Academic research, novel methodology demonstration

""")
        
        f.write(f"""
{'='*80}
DEPLOYMENT GUIDELINES
{'='*80}

Priority Model Selection:
  1. GRU_LSTM: Balanced efficiency + accuracy (recommended for general use)
  2. ResNet_LSTM: Maximum accuracy for complex scenarios
  3. Multi_Branch: Best sensor fusion for multi-scale patterns
  4. LSTM_Autoencoder: Dual-purpose anomaly detection + RUL

Integration Steps:
  1. Load saved model from outputs/{dataset}/[model]/models/
  2. Load preprocessing artifacts from outputs/{dataset}/[model]/artifacts/
  3. Implement real-time prediction pipeline with sensor data
  4. Set up monitoring dashboard with health metrics
  5. Configure maintenance scheduling based on RUL predictions

{'='*80}
END OF REPORT
{'='*80}
""")
    
    print(f"✅ Detailed comparison report saved to {report_path}")


def run_quick_test():
    """Quick test with one priority model for debugging"""
    print("\n🚀 Running Quick Test Pipeline\n")
    
    pipeline = PredictiveMaintenancePipeline(
        data_path='data',
        output_dir='outputs/quick_test',
        enable_logs=False
    )
    
    results = pipeline.run_complete_pipeline(
        dataset='FD001',
        architecture='gru_lstm',  # Test with priority model
        sequence_length=30,  # Smaller for quick test
        epochs=20,  # Fewer epochs
        n_fleet_aircraft=3,
        run_priority_comparison=False,
        save_artifacts=True
    )
    
    if results.get('pipeline_completed'):
        print("\n✅ Quick test completed successfully!")
        print(results['final_report'])
    else:
        print("\n❌ Quick test failed!")
    
    return results


if __name__ == "__main__":
    # Uncomment the mode you want to run:
    
    # Full pipeline with priority models
    main()
    
    # Quick test mode (uncomment to use)
    # run_quick_test()
    
    warnings.filterwarnings("ignore")