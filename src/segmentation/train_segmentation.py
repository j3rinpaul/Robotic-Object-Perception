from ultralytics import YOLO
import torch
import multiprocessing

def main():
    DATA_YAML = "datasets/processed/coco128-seg/data.yaml"

    # Check GPU availability
    if torch.cuda.is_available():
        device = 0
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("CUDA unavailable. Using CPU.")

    # Load pretrained YOLO segmentation model
    model = YOLO("yolo11n-seg.pt")

    # Fine-tune on your dataset
    results = model.train(
        data=DATA_YAML,
        epochs=20,
        imgsz=640,
        batch=4,
        device=device,
        workers=0,
        patience=5,
        project="outputs/day05",
        name="yolo11n_seg_experiment",
        exist_ok=True,
        plots=True
    )

    print("Training completed.")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()



'''
configure gpu is available -> load the segmentation model -> train the model using the data.yaml (edit the batchsize and image size if it is hectic for the gpu) -> test the results
full finetuning - no backbone freezing

'''