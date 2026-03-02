import fiftyone as fo
import fiftyone.zoo as foz
import os
import yaml
import shutil

def download_and_format_dataset():
    """
    Downloads images for specific Unsafe activities from Google's OpenImages V7 dataset
    and formats them perfectly for YOLOv11 training.
    """
    
    # The specific classes we want to download that represent our Unsafe activities
    # OpenImages has these exact string matches
    target_classes = ["Fire", "Waste"] 
    # Note: "Fighting" is usually an action classification not a bounding box in OpenImages,
    # but we will start with Fire and Waste to prove the pipeline works, then we can expand.
    
    dataset_dir = os.path.join(os.getcwd(), "unsafe_dataset")
    
    print("Downloading 'Fire' and 'Waste' datasets from Google OpenImages...")
    
    # Download 200 images for training and 50 for validation to be quick but effective
    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=target_classes,
        max_samples=200,
        dataset_name="unsafe_train",
    )
    
    val_dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        classes=target_classes,
        max_samples=50,
        dataset_name="unsafe_val",
    )
    
    print("\nFormatting for YOLO...")
    
    # Export the dataset into YOLO format
    export_dir = dataset_dir
    
    if os.path.exists(export_dir):
        shutil.rmtree(export_dir)
        
    dataset.export(
        export_dir=export_dir,
        dataset_type=fo.types.YOLOv5Dataset,
        split="train",
        classes=target_classes,
    )
    
    val_dataset.export(
        export_dir=export_dir,
        dataset_type=fo.types.YOLOv5Dataset,
        split="val",
        classes=target_classes,
    )
    
    # FiftyOne creates a data.yaml, but we need to ensure it's perfectly pathed for YOLOv11
    yaml_path = os.path.join(export_dir, "dataset.yaml")
    
    if os.path.exists(yaml_path):
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
            
        # Fix absolute paths to make it portable
        data['path'] = export_dir
        data['train'] = 'images/train'
        data['val'] = 'images/val'
        
        with open(yaml_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
            
        print(f"\n✅ Dataset successfully downloaded and formatted at: {export_dir}")
        print(f"✅ Configuration file created at: {yaml_path}")
        print("\nYou can now run training using this dataset!")
    else:
        print("\n❌ Error: dataset.yaml was not generated properly.")

if __name__ == "__main__":
    download_and_format_dataset()
