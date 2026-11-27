
from ultralytics import YOLO

# Paths
MODEL_PATH = (
    r"runs\segment\outputs\day05\yolo11n_seg_experiment\weights\best.pt"
)

DATA_YAML = "datasets/processed/coco128-seg/data.yaml"

# Load trained model
model = YOLO(MODEL_PATH)

print("Evaluating segmentation model...")

# Evaluate on validation dataset
metrics = model.val(
    data=DATA_YAML,
    split="val",
    imgsz=640,
    batch=4,
    workers=0,
    plots=True,
    project="outputs/day07",
    name="validation",
    exist_ok=True
)


print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")


print(f"Precision: {metrics.seg.mp:.4f}")
print(f"Recall:    {metrics.seg.mr:.4f}")
print(f"mAP50:     {metrics.seg.map50:.4f}")
print(f"mAP50-95:  {metrics.seg.map:.4f}")
f1 = 2*metrics.box.mp*metrics.box.mr/(metrics.box.mp+metrics.box.mr)
print(f"F1 score = {f1}")

print("\nEvaluation completed.")

'''
600 images -> how many was correctly predicted -> consider if 300 was predicted correctly and the rest was predicted incorrectly

TP = 300
FP = 300

Precision = 300/600 out the every 100 predictions 50 of them would be correct; out of everyprediction how many of them where right or correct predictions

Recall = how many of the actual objects present in the scene did the model find; if the image has 10 cars and the model only find 7 then the recall is given by 7/10 = 0.70


Precision: 0.5676  //out of 100 predicitions only 56 of them are correctly identified
Recall:    0.6541  // out of 100 items present only 65 of them were identified
mAP50:     0.7480
mAP50-95:  0.5822
Precision: 0.5160
Recall:    0.7001
mAP50:     0.6895 mean average precision at or have iou more than 50
mAP50-95:  0.4874  mean of such 10 mAP from 50 till 95

'''