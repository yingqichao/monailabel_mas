import os
import json
import torch
import argparse
from typing import Dict, List, Tuple
from tqdm import tqdm
import numpy as np
from monai.data import DataLoader
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityRanged, EnsureTyped

from seg_pancreas_metadata_classification import seg_pancreas_metadata_classification
from data_factory.three_d_slices_factory import DataFactory

def extract_metadata_for_sample(model: seg_pancreas_metadata_classification, 
                              data: Dict, 
                              device: torch.device) -> Dict:
    """Extract metadata for a single sample."""
    try:
        # Prepare input
        input_image = data["image"].to(device)
        
        # Get model outputs
        with torch.no_grad():
            outputs, aux_outputs = model.backbone_model_factory.model(input_image, predict_targets={"main"})
            outputs_main = outputs["main"]
            max_sdf_value = outputs_main.max().item()
            last_feat = aux_outputs["subtask_input"]
            
            # Get ROI and metadata
            subtask_input, bbx_info = model.get_roi(
                feat=last_feat.detach(),
                masks=[outputs_main],
                max_sdf_value=max_sdf_value
            )
            
            # Format metadata
            metadata = {
                "height": float(bbx_info[0]),
                "width": float(bbx_info[1]),
                "slice": float(bbx_info[2]),
                "max_sdf": float(max_sdf_value)
            }
            
            return metadata
            
    except Exception as e:
        print(f"Error processing sample: {str(e)}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Extract metadata from segmentation samples")
    parser.add_argument("--output_json", type=str, required=True, help="Output JSON file path")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for processing")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading")
    args = parser.parse_args()

    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = seg_pancreas_metadata_classification()
    model = model.to(device)
    model.eval()

    # Initialize data factory
    data_factory = DataFactory()
    data_factory.prepare_data_typical_3d()

    # Get data loaders for all sets
    sets = {
        "train": data_factory.train_loader,
        "val": data_factory.val_loader,
        "test": data_factory.test_loader
    }
    all_metadata = {}

    for set_name, data_loader in sets.items():
        if data_loader is None:
            continue
            
        print(f"Processing {set_name} set...")
        set_metadata = {}
        
        for batch in tqdm(data_loader, desc=f"Processing {set_name} samples"):
            for idx in range(len(batch["image"])):
                sample_name = batch["image_meta_dict"]["filename_or_obj"][idx]
                metadata = extract_metadata_for_sample(model, batch, device)
                
                if metadata is not None:
                    set_metadata[sample_name] = metadata

        all_metadata[set_name] = set_metadata

    # Save to JSON
    with open(args.output_json, 'w') as f:
        json.dump(all_metadata, f, indent=4)

    print(f"Metadata extraction complete. Results saved to {args.output_json}")

if __name__ == "__main__":
    main() 