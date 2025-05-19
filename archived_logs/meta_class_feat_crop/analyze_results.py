import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
import re
import os

def parse_log_file(log_file):
    print(f"Attempting to read file: {log_file}")
    results = {}
    current_type = None
    current_phase = None
    
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            
            # Split content by type sections
            type_sections = re.split(r'Type: (\d+|origin)', content)[1:]
            
            for i in range(0, len(type_sections), 2):
                type_name = type_sections[i]
                section_content = type_sections[i+1]
                
                print(f"\nProcessing type: {type_name}")
                results[type_name] = {'G': {'preds': [], 'gts': []}, 'kuosan': {'preds': [], 'gts': []}}
                
                # Extract G phase data
                g_preds_match = re.search(r'\[G phase\] all_soft_preds: \[(.*?)\]', section_content)
                g_gts_match = re.search(r'\[G phase\] all_GTs: \[(.*?)\]', section_content)
                
                if g_preds_match and g_gts_match:
                    g_preds = [float(x) for x in g_preds_match.group(1).split(', ')]
                    g_gts = [int(x) for x in g_gts_match.group(1).split(', ')]
                    results[type_name]['G']['preds'] = g_preds
                    results[type_name]['G']['gts'] = g_gts
                    print(f"Found {len(g_preds)} G phase predictions and {len(g_gts)} ground truths")
                
                # Extract kuosan phase data
                kuosan_preds_match = re.search(r'\[kuosan phase\] all_soft_preds: \[(.*?)\]', section_content)
                kuosan_gts_match = re.search(r'\[kuosan phase\] all_GTs: \[(.*?)\]', section_content)
                
                if kuosan_preds_match and kuosan_gts_match:
                    kuosan_preds = [float(x) for x in kuosan_preds_match.group(1).split(', ')]
                    kuosan_gts = [int(x) for x in kuosan_gts_match.group(1).split(', ')]
                    results[type_name]['kuosan']['preds'] = kuosan_preds
                    results[type_name]['kuosan']['gts'] = kuosan_gts
                    print(f"Found {len(kuosan_preds)} kuosan phase predictions and {len(kuosan_gts)} ground truths")
    
    except Exception as e:
        print(f"Error reading file: {e}")
        return {}
    
    # Remove any types that don't have complete data
    complete_results = {}
    for type_name, data in results.items():
        if (len(data['G']['preds']) > 0 and len(data['G']['gts']) > 0 and
            len(data['kuosan']['preds']) > 0 and len(data['kuosan']['gts']) > 0):
            complete_results[type_name] = data
    
    print(f"\nTotal types with complete data: {len(complete_results)}")
    return complete_results

def calculate_metrics(preds, gts, threshold=0.5):
    # Convert soft predictions to binary predictions
    binary_preds = [1 if p >= threshold else 0 for p in preds]
    
    # Calculate confusion matrix
    cm = confusion_matrix(gts, binary_preds)
    
    # Calculate accuracy
    accuracy = np.sum(np.diag(cm)) / np.sum(cm)
    
    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(gts, preds)
    roc_auc = auc(fpr, tpr)
    
    return cm, accuracy, fpr, tpr, roc_auc

def plot_roc_curve(fpr, tpr, roc_auc, title, save_path):
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {title}')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def analyze_type(type_name, data, output_dir):
    print(f"\n{'='*50}")
    print(f"Analyzing type: {type_name}")
    print(f"{'='*50}")
    
    # Process G phase
    g_cm, g_accuracy, g_fpr, g_tpr, g_auc = calculate_metrics(
        data['G']['preds'], data['G']['gts'])
    
    print(f"\nG Phase Results:")
    print(f"Confusion Matrix:\n{g_cm}")
    print(f"Accuracy: {g_accuracy:.4f}")
    print(f"AUC: {g_auc:.4f}")
    
    plot_roc_curve(
        g_fpr, g_tpr, g_auc,
        f'G Phase - {type_name}',
        f'{output_dir}/roc_g_{type_name}.png'
    )
    
    # Process kuosan phase
    kuosan_cm, kuosan_accuracy, kuosan_fpr, kuosan_tpr, kuosan_auc = calculate_metrics(
        data['kuosan']['preds'], data['kuosan']['gts'])
    
    print(f"\nKuosan Phase Results:")
    print(f"Confusion Matrix:\n{kuosan_cm}")
    print(f"Accuracy: {kuosan_accuracy:.4f}")
    print(f"AUC: {kuosan_auc:.4f}")
    
    plot_roc_curve(
        kuosan_fpr, kuosan_tpr, kuosan_auc,
        f'Kuosan Phase - {type_name}',
        f'{output_dir}/roc_kuosan_{type_name}.png'
    )
    
    # Save results to a text file
    with open(f'{output_dir}/results_{type_name}.txt', 'w') as f:
        f.write(f"Analysis Results for Type: {type_name}\n")
        f.write("="*50 + "\n\n")
        
        f.write("G Phase Results:\n")
        f.write("-"*20 + "\n")
        f.write(f"Confusion Matrix:\n{g_cm}\n")
        f.write(f"Accuracy: {g_accuracy:.4f}\n")
        f.write(f"AUC: {g_auc:.4f}\n\n")
        
        f.write("Kuosan Phase Results:\n")
        f.write("-"*20 + "\n")
        f.write(f"Confusion Matrix:\n{kuosan_cm}\n")
        f.write(f"Accuracy: {kuosan_accuracy:.4f}\n")
        f.write(f"AUC: {kuosan_auc:.4f}\n")

def main():
    log_file = 'result_epoch34.log'
    print(f"Starting analysis of {log_file}")
    
    results = parse_log_file(log_file)
    
    if not results:
        print("No results found. Exiting.")
        return
    
    # Create output directory
    output_dir = 'analysis_results'
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created output directory: {output_dir}")
    
    # Process each type
    for type_name, data in results.items():
        analyze_type(type_name, data, output_dir)
        print(f"\nAnalysis for type {type_name} completed and saved to {output_dir}/")

if __name__ == "__main__":
    main() 