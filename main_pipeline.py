"""
Main Pipeline Orchestrator

This is the main entry point that orchestrates the entire RUL prediction
and fleet optimization pipeline using the modular components.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import warnings
from pathlib import Path
from typing import Dict
import warnings
# Add src to path for imports
sys.path.append('src')

# Import modular components
from data.loader import CMAPSSDataLoader
from data.preprocessor import CMAPSSPreprocessor
from models.architectures import ModelBuilder
from models.losses import LossSelector
from models.training import ModelTrainer, ModelCompiler
from optimization.fleet_manager import FleetOptimizationSystem
from evaluation.metrics import ComprehensiveEvaluator
from evaluation.visualization import ResultsVisualizer

# Suppress warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)


class PredictiveMaintenancePipeline:
    """Main pipeline class that orchestrates all components"""
    
    def __init__(self, data_path: str = 'data', output_dir: str = 'outputs'):
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        
        # Create output directories
        self._create_directories()
        
        # Initialize components
        self.data_loader = CMAPSSDataLoader(data_path)
        self.preprocessor = CMAPSSPreprocessor()
        self.model_builder = ModelBuilder()
        self.model_compiler = ModelCompiler()
        self.trainer = ModelTrainer(str(self.output_dir / 'models'))
        self.evaluator = ComprehensiveEvaluator()
        self.visualizer = ResultsVisualizer(str(self.output_dir / 'plots'))
        
        # Pipeline state
        self.train_data = None
        self.test_data = None
        self.rul_truth = None
        self.model = None
        self.training_history = None
        self.preprocessing_artifacts = None
        
    def _create_directories(self):
        directories = ['models', 'plots', 'reports', 'artifacts']
        for dir_name in directories:
            (self.output_dir / dir_name).mkdir(parents=True, exist_ok=True)
    
    def load_data(self, dataset: str = 'FD001') -> bool:
        print("STEP 1: Loading data...")
        
        self.train_data, self.test_data, self.rul_truth = self.data_loader.load_dataset(dataset)
        
        if self.train_data is not None:
            print(f"Successfully loaded {dataset} dataset")
            return True
        else:
            print(f"Failed to load {dataset} dataset")
            return False
    
    def preprocess_data(self, sequence_length: int = 50, overlap: float = 0.5) -> bool:
        print("STEP 2: Preprocessing data...")
        
        if self.train_data is None:
            print("No training data loaded. Call load_data() first.")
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
            
            print("Data preprocessing completed successfully")
            return True
            
        except Exception as e:
            print(f"Preprocessing failed: {str(e)}")
            return False
    
    def _split_train_validation(self, val_split: float = 0.2):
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
        
        print(f"Train-validation split: {len(self.X_train_split)} train, {len(self.X_val)} validation samples")
    
    def build_and_train_model(self, architecture: str = 'advanced', 
                             epochs: int = 100, batch_size: int = 64,
                             learning_rate: float = 0.001, loss_type: str = 'asymmetric') -> bool:
        print("STEP 3: Building and training model...")
        
        if not hasattr(self, 'X_train_split'):
            print("No preprocessed data available. Call preprocess_data() first.")
            return False
        
        try:
            # Build model
            input_shape = (self.X_train_split.shape[1], self.X_train_split.shape[2])
            self.model = self.model_builder.build_model(architecture, input_shape)
            
            # Compile model
            self.model = self.model_compiler.compile_model(
                self.model, learning_rate=learning_rate, loss_type=loss_type
            )
            
            # Train model
            self.training_history = self.trainer.train_model(
                self.model, self.X_train_split, self.y_train_split,
                self.X_val, self.y_val, epochs=epochs, batch_size=batch_size,
                model_name=f'{architecture}_rul_model'
            )
            
            print("Model training completed successfully")
            return True
            
        except Exception as e:
            print(f"Model training failed: {str(e)}")
            return False
    
    def evaluate_model(self, generate_plots: bool = True) -> Dict:
        print("STEP 4: Evaluating model...")
        
        if self.model is None:
            print("No trained model available. Call build_and_train_model() first.")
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
            print("Training Performance:")
            print(self.evaluator.generate_evaluation_summary(train_evaluation))
            
            print("Validation Performance:")
            print(self.evaluator.generate_evaluation_summary(val_evaluation))
            
            # Generate plots if requested
            if generate_plots:
                print("Generating visualization plots...")
                self.visualizer.plot_comprehensive_results(
                    self.y_val, y_pred_val, self.training_history,
                    title="RUL Prediction Model Performance"
                )
                print("Plots saved to outputs/plots/")
            
            evaluation_results = {
                'training': train_evaluation,
                'validation': val_evaluation,
                'predictions': {
                    'y_train_true': self.y_train_split,
                    'y_train_pred': y_pred_train,
                    'y_val_true': self.y_val,
                    'y_val_pred': y_pred_val
                }
            }
            
            return evaluation_results
            
        except Exception as e:
            print(f"Model evaluation failed: {str(e)}")
            return {}
    
    def run_fleet_optimization_demo(self, n_aircraft: int = 5) -> Dict:
        print("STEP 5: Running fleet optimization demo...")
        
        if self.model is None or self.preprocessing_artifacts is None:
            print("Missing trained model or preprocessing artifacts.")
            return {}
        
        try:
            # Initialize fleet optimization system
            fleet_optimizer = FleetOptimizationSystem(
                self.model,
                self.preprocessing_artifacts['scaler'],
                self.preprocessing_artifacts['selected_features']
            )
            
            # Create sample fleet data
            print(f"Creating sample fleet with {n_aircraft} aircraft...")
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
            print(f"Fleet report saved to {report_path}")
            
            return fleet_results
            
        except Exception as e:
            print(f"Fleet optimization demo failed: {str(e)}")
            return {}
    
    def _create_sample_fleet_data(self, n_aircraft: int) -> Dict[str, pd.DataFrame]:
        """Create sample fleet data for demonstration"""
        fleet_data = {}
        
        # Use validation engines as sample aircraft
        unique_engines = np.unique(self.engine_ids_train)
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
        
        print(f"Preprocessing artifacts saved to {artifacts_dir}")
    
    def save_model(self, model_name: str = 'best_rul_model'):
        """Save the trained model"""
        if self.model is None:
            print("No trained model to save.")
            return False
        
        model_path = self.output_dir / 'models' / f'{model_name}.h5'
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
        return True
    
    def generate_final_report(self, evaluation_results: Dict, 
                            fleet_results: Dict) -> str:
        
        val_metrics = evaluation_results.get('validation', {}).get('basic_metrics', {})
        
        report = f"""
PREDICTIVE MAINTENANCE PIPELINE - FINAL REPORT
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

MODEL PERFORMANCE
• Validation RMSE: {val_metrics.get('RMSE', 0):.2f} cycles
• Validation MAE: {val_metrics.get('MAE', 0):.2f} cycles
• R² Score: {val_metrics.get('R2_Score', 0):.3f}
• NASA Score: {evaluation_results.get('validation', {}).get('nasa_score', 0):.4f}

FLEET ANALYSIS
• Aircraft Analyzed: {fleet_results.get('health_summary', {}).get('total_aircraft', 0)}
• Critical Status: {fleet_results.get('health_summary', {}).get('critical_aircraft', 0)}
• Maintenance Cost: ${fleet_results.get('maintenance_costs', {}).get('total_cost', 0):,.0f}

OUTPUT FILES
• Model: outputs/models/
• Plots: outputs/plots/
• Reports: outputs/reports/
• Artifacts: outputs/artifacts/

PIPELINE STATUS: COMPLETED SUCCESSFULLY
        """
        
        # Save final report
        report_path = self.output_dir / 'reports' / 'final_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        return report
    
    def run_complete_pipeline(self, dataset: str = 'FD001', 
                            architecture: str = 'advanced',
                            sequence_length: int = 50,
                            epochs: int = 100,
                            n_fleet_aircraft: int = 5) -> Dict:
        print(f"Starting complete predictive maintenance pipeline for {dataset} with {architecture} architecture")
        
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
        
        # Step 5: Fleet optimization demo
        fleet_results = self.run_fleet_optimization_demo(n_fleet_aircraft)
        results['fleet_optimization'] = fleet_results
        
        # Step 6: Save model
        self.save_model()
        
        # Step 7: Generate final report
        final_report = self.generate_final_report(evaluation_results, fleet_results)
        print(final_report)
        
        results['final_report'] = final_report
        results['pipeline_completed'] = True
        
        print("Pipeline completed successfully!")
        return results


def main():
    config = {
        'data_path': 'data',
        'datasets': ['FD001', 'FD002', 'FD003', 'FD004'],  # all subsets
        'architectures': [
            'advanced',
            'standard',
            'lightweight',
            'lstm'
        ],
        'sequence_length': 50,
        'epochs': 100,
        'n_fleet_aircraft': 5
    }
    
    all_results = {}

    for dataset in config['datasets']:
        print(f"\nRunning experiments on dataset: {dataset}")
        dataset_results = {}
        
        for arch in config['architectures']:
            print(f"\nRunning pipeline for dataset: {dataset}, architecture: {arch}")
            
            # Create separate output directory for each dataset+architecture combination
            output_dir = f'outputs/{dataset}/{arch}'
            
            pipeline = PredictiveMaintenancePipeline(
                data_path=config['data_path'],
                output_dir=output_dir
            )
            
            results = pipeline.run_complete_pipeline(
                dataset=dataset,
                architecture=arch,
                sequence_length=config['sequence_length'],
                epochs=config['epochs'],
                n_fleet_aircraft=config['n_fleet_aircraft']
            )
            
            dataset_results[arch] = results
        
        all_results[dataset] = dataset_results

        # Comparison summary for this dataset
        print(f"\nComparison summary for {dataset}:")
        comparison_table = []
        for arch, res in dataset_results.items():
            if res.get('pipeline_completed'):
                val_metrics = res['evaluation']['validation']['basic_metrics']
                nasa_score = res['evaluation']['validation']['nasa_score']
                comparison_table.append({
                    "Architecture": arch,
                    "RMSE": val_metrics['RMSE'],
                    "MAE": val_metrics['MAE'],
                    "R²": val_metrics['R2_Score'],
                    "NASA Score": nasa_score
                })
            else:
                comparison_table.append({
                    "Architecture": arch,
                    "RMSE": None,
                    "MAE": None,
                    "R²": None,
                    "NASA Score": None
                })
        
        df = pd.DataFrame(comparison_table)
        print(df.to_string(index=False, float_format="%.3f"))
        
        # Save per-dataset summary to the root outputs folder
        os.makedirs('outputs', exist_ok=True)
        df.to_csv(f"outputs/comparison_summary_{dataset}.csv", index=False)
        print(f"Saved comparison summary to outputs/comparison_summary_{dataset}.csv")


if __name__ == "__main__":
    main()
    warnings.filterwarnings("ignore")