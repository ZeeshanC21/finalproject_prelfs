"""
fix_feature_order.py - Diagnose and fix feature order issues

The problem: Your saved feature_columns.pkl has wrong order:
['op_setting1', 'op_setting2', 'op_setting3', 'sensor_13', 'sensor_3', ...]

Should be:
['op_setting1', 'op_setting2', 'op_setting3', 'sensor_1', 'sensor_2', 'sensor_3', ...]

This causes the scaler to apply wrong transformations!
"""

import joblib
import numpy as np
from pathlib import Path

def check_feature_order(dataset='FD001', model_type='lstm_autoencoder', outputs_path='../outputs'):
    """Check if feature order is correct"""
    print(f"\n{'='*70}")
    print(f"🔍 CHECKING FEATURE ORDER FOR {model_type}")
    print(f"{'='*70}\n")
    
    features_path = Path(outputs_path) / dataset / model_type / "artifacts" / "feature_columns.pkl"
    
    if not features_path.exists():
        print(f"❌ Feature columns file not found: {features_path}")
        return None
    
    features = joblib.load(features_path)
    
    print(f"✓ Loaded feature columns: {len(features)} features")
    print(f"\nActual order:")
    for i, col in enumerate(features):
        print(f"  {i:2d}. {col}")
    
    # Check if order is correct
    expected_order = [f'op_setting{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]
    
    print(f"\n\nExpected order:")
    for i, col in enumerate(expected_order):
        print(f"  {i:2d}. {col}")
    
    # Compare
    mismatches = []
    for i, (actual, expected) in enumerate(zip(features, expected_order)):
        if actual != expected:
            mismatches.append((i, actual, expected))
    
    if mismatches:
        print(f"\n❌ FOUND {len(mismatches)} MISMATCHES:")
        for i, actual, expected in mismatches[:10]:  # Show first 10
            print(f"  Position {i}: '{actual}' should be '{expected}'")
        
        return False, features
    else:
        print(f"\n✅ Feature order is CORRECT!")
        return True, features

def check_scaler_feature_alignment(dataset='FD001', model_type='lstm_autoencoder', outputs_path='../outputs'):
    """Check if scaler expects the same feature order"""
    print(f"\n{'='*70}")
    print(f"🔧 CHECKING SCALER-FEATURE ALIGNMENT")
    print(f"{'='*70}\n")
    
    scaler_path = Path(outputs_path) / dataset / model_type / "artifacts" / "feature_scaler.pkl"
    features_path = Path(outputs_path) / dataset / model_type / "artifacts" / "feature_columns.pkl"
    
    scaler = joblib.load(scaler_path)
    features = joblib.load(features_path)
    
    print(f"Scaler expects: {scaler.n_features_in_} features")
    print(f"Feature list has: {len(features)} features")
    
    if scaler.n_features_in_ != len(features):
        print(f"\n❌ COUNT MISMATCH!")
        return False
    
    # Show scaler stats for each feature
    print(f"\n📊 Scaler Statistics by Feature:")
    print(f"{'Index':<6} {'Feature':<15} {'Mean':<12} {'Scale':<12} {'Expected Mean':<15}")
    print(f"{'-'*70}")
    
    # Expected means for C-MAPSS data
    expected_means = {
        'op_setting1': 0.0,
        'op_setting2': 0.0, 
        'op_setting3': 100.0,
        'sensor_1': 518.67,
        'sensor_2': 642.0,
        'sensor_3': 1589.0,
        'sensor_4': 1400.0,
        'sensor_11': 47.0,
        'sensor_13': 2388.0
    }
    
    problems = []
    
    for i, col in enumerate(features):
        mean = scaler.mean_[i]
        scale = scaler.scale_[i]
        expected = expected_means.get(col, '?')
        
        # Check if mean matches expected
        if col in expected_means:
            diff = abs(mean - expected_means[col])
            if diff > 50:  # Significant mismatch
                problems.append((i, col, mean, expected))
                marker = "❌"
            else:
                marker = "✓"
        else:
            marker = " "
        
        print(f"{marker} {i:<6} {col:<15} {mean:>10.2f}  {scale:>10.2f}  {str(expected):>15}")
    
    if problems:
        print(f"\n❌ FOUND {len(problems)} ALIGNMENT ISSUES:")
        for i, col, actual_mean, expected_mean in problems:
            print(f"  Position {i} ({col}): mean={actual_mean:.1f}, expected≈{expected_mean}")
        print(f"\nThis means the scaler was trained with features in DIFFERENT ORDER!")
        return False
    else:
        print(f"\n✅ Scaler alignment looks good!")
        return True

def create_correct_feature_order():
    """Create the correct feature order for C-MAPSS"""
    return [f'op_setting{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]

def suggest_fix():
    """Provide recommendations"""
    print(f"\n{'='*70}")
    print(f"💡 RECOMMENDED FIXES")
    print(f"{'='*70}\n")
    
    print("The issue is feature order mismatch. Two options:\n")
    
    print("OPTION 1: Retrain with correct feature order")
    print("  - Go back to your training script")
    print("  - Ensure features are extracted in this order:")
    print("    ['op_setting1', 'op_setting2', 'op_setting3', 'sensor_1', ..., 'sensor_21']")
    print("  - Retrain all models")
    print()
    
    print("OPTION 2: Fix the simulator data extraction (QUICK FIX)")
    print("  - Update RealDataFlightSimulator.create_sensor_dataframe()")
    print("  - Ensure columns are ordered to match training:")
    
    correct_order = create_correct_feature_order()
    print(f"    columns = {correct_order}")
    print(f"    return trajectory_df[columns]")
    print()
    
    print("OPTION 3: Load features in saved order (CURRENT APPROACH)")
    print("  - Use the saved feature_columns.pkl order")
    print("  - BUT: This only works if scaler was trained with same order")
    print("  - Based on diagnostic, this seems to be the issue")

if __name__ == "__main__":
    print(f"\n{'#'*70}")
    print(f"# FEATURE ORDER DIAGNOSTIC")
    print(f"{'#'*70}\n")
    
    # Check all models
    for model_type in ['lstm_autoencoder', 'gru_lstm', 'multi_branch', 'resnet_lstm']:
        is_correct, features = check_feature_order('FD001', model_type)
        
        if not is_correct:
            check_scaler_feature_alignment('FD001', model_type)
        
        print("\n" + "="*70 + "\n")
    
    suggest_fix()
    
    print(f"\n{'#'*70}")
    print(f"# END DIAGNOSTIC")
    print(f"{'#'*70}\n")