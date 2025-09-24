# import streamlit as st
# import os
# import glob
# from PIL import Image
# import pandas as pd
# import re

# # Set page config
# st.set_page_config(
#     page_title="Results Dashboard",
#     layout="wide"
# )

# # Title
# st.title("Results Dashboard (Tentative, will be replaced with fleet management dashboard once the algorithm is implemented)")
# st.markdown("---")

# # Base directory
# BASE_DIR = "outputs"
# DATASETS = ["FD001", "FD002", "FD003", "FD004"]
# MODELS = [
#     "advanced",
#     "cnn_lstm_attention",
#     "ensemble",
#     "lightweight",
#     "lstm",
#     "resnet_lstm",
#     "standard",
#     "transformer"
# ]

# def load_image(image_path):
#     """Load and return an image"""
#     try:
#         return Image.open(image_path)
#     except Exception as e:
#         st.error(f"Error loading image {image_path}: {str(e)}")
#         return None

# def parse_report(report_content):
#     """Parse report content and extract metrics"""
#     metrics = {}
    
#     # Define mapping for different possible metric names
#     mapping = {
#         "Validation RMSE": "RMSE",
#         "RMSE": "RMSE",
#         "Validation MAE": "MAE", 
#         "MAE": "MAE",
#         "R² Score": "R² Score",
#         "R2 Score": "R² Score",
#         "NASA Score": "NASA Score",
#         "Total Epochs": "Total Epochs",
#         "Best Epoch": "Best Epoch",
#         "Final NASA Score": "Final NASA Score",
#         "Final R² Score": "Final R² Score",
#         "Training Time": "Training Time"
#     }

#     # Split content into lines and process each line
#     lines = report_content.split('\n')
    
#     for line in lines:
#         line = line.strip()
        
#         # Skip empty lines and section headers
#         if not line or line.isupper() or line.startswith('=') or line.startswith('-'):
#             continue
            
#         # Remove bullet points and extra whitespace
#         line = line.strip("• ").strip("- ").strip()
        
#         # Look for colon-separated key-value pairs
#         if ":" in line:
#             parts = line.split(":", 1)
#             if len(parts) == 2:
#                 key = parts[0].strip()
#                 value = parts[1].strip()
                
#                 # Extract numeric value
#                 # Handle different formats: "21.69 cycles", "0.750", "$0", "True", etc.
#                 numeric_match = re.search(r'[-+]?\d*\.?\d+', value)
#                 if numeric_match:
#                     try:
#                         numeric_value = float(numeric_match.group())
                        
#                         # Map the key to standardized name
#                         if key in mapping:
#                             standardized_key = mapping[key]
#                             metrics[standardized_key] = numeric_value
#                         else:
#                             # Store with original key if not in mapping
#                             metrics[key] = numeric_value
#                     except ValueError:
#                         # If conversion fails, store as string
#                         if key in mapping:
#                             metrics[mapping[key]] = value
#                         else:
#                             metrics[key] = value
#                 else:
#                     # No numeric value found, store as string
#                     if key in mapping:
#                         metrics[mapping[key]] = value
#                     else:
#                         metrics[key] = value

#     return metrics


# def load_report(report_path):
#     """Load and return report content"""
#     try:
#         with open(report_path, 'r', encoding='utf-8') as f:
#             content = f.read()
#         return content
#     except Exception as e:
#         st.error(f"Error loading report {report_path}: {str(e)}")
#         return None

# def display_plots(plots_dir, dataset, model):
#     """Display all plots from a plots directory"""
#     if not os.path.exists(plots_dir):
#         st.warning(f"Plots directory not found: {plots_dir}")
#         return

#     # Get all image files
#     image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.gif', '*.bmp']
#     image_files = []
#     for ext in image_extensions:
#         image_files.extend(glob.glob(os.path.join(plots_dir, ext)))

#     if not image_files:
#         st.info(f"No plots found in {plots_dir}")
#         return

#     st.subheader(f"{dataset} - {model.title()} Model Plots")

#     # Display images in columns
#     cols_per_row = 2
#     for i in range(0, len(image_files), cols_per_row):
#         cols = st.columns(cols_per_row)
#         for j, col in enumerate(cols):
#             if i + j < len(image_files):
#                 image_path = image_files[i + j]
#                 image = load_image(image_path)
#                 if image:
#                     filename = os.path.basename(image_path)
#                     col.image(image, caption=filename, use_column_width=True)

# def display_report(reports_dir, dataset, model):
#     """Display report from reports directory and return metrics"""
#     if not os.path.exists(reports_dir):
#         st.warning(f"Reports directory not found: {reports_dir}")
#         return None
    
#     # Look for report files (prioritize final_report.txt)
#     report_files = glob.glob(os.path.join(reports_dir, "*.txt"))
    
#     if not report_files:
#         st.info(f"No reports found in {reports_dir}")
#         return None
    
#     # Prioritize final_report.txt if it exists
#     final_report = os.path.join(reports_dir, "final_report.txt")
#     if os.path.exists(final_report):
#         report_path = final_report
#     else:
#         report_path = report_files[0]
    
#     report_content = load_report(report_path)
    
#     if report_content:
#         st.subheader(f"{dataset} - {model.title()} Model Report")
        
#         # Parse and display key metrics
#         metrics = parse_report(report_content)
        
#         if metrics:
#             # Create columns for metrics display
#             col1, col2, col3, col4 = st.columns(4)
            
#             with col1:
#                 if 'RMSE' in metrics:
#                     st.metric("RMSE", f"{metrics['RMSE']:.2f}" if isinstance(metrics['RMSE'], (int, float)) else metrics['RMSE'])
#                 if 'Total Epochs' in metrics:
#                     st.metric("Total Epochs", int(metrics['Total Epochs']) if isinstance(metrics['Total Epochs'], (int, float)) else metrics['Total Epochs'])
            
#             with col2:
#                 if 'MAE' in metrics:
#                     st.metric("MAE", f"{metrics['MAE']:.2f}" if isinstance(metrics['MAE'], (int, float)) else metrics['MAE'])
#                 if 'Best Epoch' in metrics:
#                     st.metric("Best Epoch", int(metrics['Best Epoch']) if isinstance(metrics['Best Epoch'], (int, float)) else metrics['Best Epoch'])
            
#             with col3:
#                 if 'R² Score' in metrics:
#                     st.metric("R² Score", f"{metrics['R² Score']:.3f}" if isinstance(metrics['R² Score'], (int, float)) else metrics['R² Score'])
#                 if 'Training Time' in metrics:
#                     st.metric("Training Time", f"{metrics['Training Time']:.2f}s" if isinstance(metrics['Training Time'], (int, float)) else metrics['Training Time'])
            
#             with col4:
#                 if 'NASA Score' in metrics:
#                     st.metric("NASA Score", f"{metrics['NASA Score']:.2f}" if isinstance(metrics['NASA Score'], (int, float)) else metrics['NASA Score'])
#                 if 'Final NASA Score' in metrics:
#                     st.metric("Final NASA Score", f"{metrics['Final NASA Score']:.2f}" if isinstance(metrics['Final NASA Score'], (int, float)) else metrics['Final NASA Score'])
        
#         # Show full report in expander
#         with st.expander("View Full Report"):
#             st.text(report_content)

#         return metrics
    
#     return None


# def main():
#     # Sidebar for navigation
#     st.sidebar.title("Navigation")

#     # Dataset selection
#     selected_dataset = st.sidebar.selectbox("Select Dataset", DATASETS)

#     # Model selection
#     selected_models = st.sidebar.multiselect(
#         "Select Models",
#         MODELS,
#         default=MODELS[:3]  # Start with fewer models selected by default
#     )

#     # Main content
#     st.header(f"Results for {selected_dataset}")

#     # Collect metrics for comparison
#     comparison_data = []

#     for model in selected_models:
#         if model in MODELS:
#             st.markdown(f"### {model.title()} Model")

#             # Create tabs for plots and reports
#             tab1, tab2 = st.tabs(["Plots", "Report"])

#             with tab1:
#                 plots_dir = os.path.join(BASE_DIR, selected_dataset, model, "plots")
#                 display_plots(plots_dir, selected_dataset, model)

#             with tab2:
#                 reports_dir = os.path.join(BASE_DIR, selected_dataset, model, "reports")
#                 metrics = display_report(reports_dir, selected_dataset, model)

#                 if metrics:
#                     # Add model and dataset info to metrics for comparison
#                     metrics_copy = metrics.copy()
#                     metrics_copy["Model"] = model
#                     metrics_copy["Dataset"] = selected_dataset
#                     comparison_data.append(metrics_copy)

#             st.markdown("---")

#     # Show comparison table
#     if comparison_data:
#         st.subheader(f"Model Comparison for {selected_dataset}")
#         df = pd.DataFrame(comparison_data)
        
#         # Reorder columns for better display
#         column_order = ["Model", "RMSE", "MAE", "R² Score", "NASA Score", "Total Epochs", "Best Epoch"]
#         available_columns = [col for col in column_order if col in df.columns]
#         other_columns = [col for col in df.columns if col not in column_order]
#         df = df[available_columns + other_columns]

#         # Find best model based on lowest RMSE
#         if "RMSE" in df.columns and df["RMSE"].notna().any():
#             best_idx = df["RMSE"].idxmin()
#             best_model = df.loc[best_idx, "Model"]
#             best_rmse = df.loc[best_idx, "RMSE"]
#             st.success(f"Best model for {selected_dataset}: **{best_model.title()}** (RMSE = {best_rmse:.2f})")

#         # Display the dataframe with better formatting
#         st.dataframe(df.style.format({
#             'RMSE': '{:.2f}',
#             'MAE': '{:.2f}', 
#             'R² Score': '{:.3f}',
#             'NASA Score': '{:.2f}',
#             'Final NASA Score': '{:.2f}',
#             'Training Time': '{:.2f}'
#         }), use_container_width=True)

# if __name__ == "__main__":
#     main()