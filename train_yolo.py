from ultralytics import YOLO
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv11 on an Unsafe Activities dataset.")
    parser.add_argument('--data', type=str, required=True, help="Path to your data.yaml file (e.g., dataset/data.yaml)")
    parser.add_argument('--epochs', type=int, default=50, help="Number of training epochs")
    parser.add_argument('--batch', type=int, default=16, help="Batch size")
    parser.add_argument('--img_size', type=int, default=640, help="Image size for training")
    parser.add_argument('--model', type=str, default='yolo11n.pt', help="Pretrained model to start from")
    parser.add_argument('--name', type=str, default='unsafe_activity_model', help="Name of the training run")
    
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Error: dataset YAML file not found at {args.data}")
        print("Please ensure you have a dataset in YOLO format with a valid data.yaml")
        return

    print(f"Loading pretrained YOLO model: {args.model}")
    model = YOLO(args.model)

    print(f"Starting training on dataset: {args.data} for {args.epochs} epochs.")
    # Train the model
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch,
        name=args.name,
        device='cpu' # Change to 0 if you have a GPU
    )
    
    print("\nTraining complete!")
    print(f"Your trained model weights are saved in: runs/detect/{args.name}/weights/best.pt")
    
if __name__ == '__main__':
    main()
