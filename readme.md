# Robotic Object Perception, 6D Pose Estimation & 3D Reconstruction

**An end-to-end computer vision pipeline for object detection, instance segmentation, multi-view geometry, camera pose estimation and 3D scene reconstruction.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![YOLO](https://img.shields.io/badge/YOLO-Object%20Perception-purple)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Overview

This project develops a modular robotic perception pipeline that combines deep learning and classical computer vision to understand objects and their surrounding 3D environment.

The system processes visual input to detect and segment objects, extract geometric information, estimate camera motion, reconstruct 3D scene structure and investigate 6D object pose estimation.

Rather than treating object detection, geometric vision and 3D reconstruction as isolated tasks, this project integrates them into a unified and reproducible computer vision workflow.

The primary objective is to explore how visual perception systems can transform 2D camera observations into meaningful geometric and spatial information for robotics applications.

## Key Objectives

- Develop object detection and instance segmentation pipelines using YOLO.
- Understand and evaluate deep learning models through controlled experiments.
- Implement camera calibration and lens distortion correction.
- Extract and match local image features using SIFT and ORB.
- Estimate epipolar geometry using Fundamental and Essential Matrices.
- Recover relative camera rotation and translation.
- Perform feature-based triangulation and 3D reconstruction.
- Explore 6D object pose estimation using pretrained models and benchmark datasets.
- Build reproducible evaluation, experiment tracking and visualisation workflows.
- Integrate individual components into a modular perception system.

## System Architecture

The project follows a modular architecture:

```text
                 CAMERA INPUT
                      |
                      v
              IMAGE PREPROCESSING
                      |
           +----------+----------+
           |                     |
           v                     v
    OBJECT DETECTION       CAMERA GEOMETRY
       (YOLO)               CALIBRATION
           |                     |
           v                     v
    INSTANCE SEGMENTATION  INTRINSIC MATRIX
           |                     |
           v                     |
    OBJECT FEATURES              |
           |                     |
           +----------+----------+
                      |
                      v
              FEATURE DETECTION
                 SIFT / ORB
                      |
                      v
              FEATURE MATCHING
                      |
                      v
               RANSAC FILTERING
                      |
                      v
             FUNDAMENTAL MATRIX
                      |
                      v
              ESSENTIAL MATRIX
                      |
                      v
            CAMERA POSE ESTIMATION
                      |
                      v
                TRIANGULATION
                      |
                      v
             3D RECONSTRUCTION
                      |
                      v
             6D OBJECT POSE
                ESTIMATION
                      |
                      v
              EVALUATION & VISUALISATION
```

*Note: The architecture represents the intended integrated workflow. Some components, such as object pose estimation and 3D reconstruction, are developed and evaluated independently before integration.*

## Project Modules

### 1. Object Detection & Instance Segmentation

Develop an object perception pipeline using YOLO segmentation models.

**Implemented and explored:**
- YOLO-based object detection.
- Bounding box and instance mask extraction.
- Dataset inspection and annotation visualisation.
- Dataset splitting and preprocessing.
- Transfer learning using pretrained YOLO weights.
- Model training and validation.
- Confidence threshold analysis.
- Precision, recall, F1-score and mAP evaluation.
- Prediction visualisation.

**Experiments:**
- Pretrained versus fine-tuned models.
- Data augmentation strategies.
- Hyperparameter tuning.
- Overfitting and regularisation analysis.
- Robustness under image degradation and changing conditions.

**Technologies:** Python, PyTorch, Ultralytics YOLO, OpenCV, NumPy.

### 2. Camera Calibration & Geometric Vision

Establish the relationship between 3D world coordinates and 2D image coordinates.

**Key concepts and implementations:**
- Pinhole camera model.
- Intrinsic and extrinsic camera parameters.
- Camera matrix estimation.
- Radial and tangential lens distortion.
- Checkerboard-based camera calibration.
- Reprojection error analysis.
- Coordinate transformations.
- Perspective projection.
- Pose estimation using Perspective-n-Point (PnP).

**Key mathematical concepts:**

Camera intrinsic matrix:

$$
K =
\begin{bmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{bmatrix}
$$

Camera projection:

$$
p \sim K\,[R \mid t]\,P
$$

**Technologies:** OpenCV, NumPy, Python.

### 3. Feature Detection & Multi-View Geometry

Explore how multiple camera observations can be used to establish geometric relationships between images.

**Implemented and explored:**
- SIFT feature detection.
- ORB feature detection.
- Keypoint descriptor extraction.
- Brute-force descriptor matching.
- Lowe's ratio test.
- RANSAC-based outlier rejection.
- Epipolar geometry.
- Fundamental Matrix estimation.
- Essential Matrix estimation.
- Relative camera pose recovery.

Fundamental Matrix constraint:

$$
p_2^{\top} F\, p_1 = 0
$$

Essential Matrix:

$$
E = K_2^{\top} F K_1
$$

This module establishes the geometric foundations required for multi-view reconstruction.

**Technologies:** OpenCV, SIFT, ORB, NumPy.

### 4. 3D Reconstruction & Structure from Motion

Investigate how 3D scene structure can be recovered from multiple 2D observations.

**Planned capabilities:**
- Two-view geometry.
- Camera pose estimation.
- Feature-based triangulation.
- Sparse point cloud generation.
- Structure from Motion (SfM).
- Camera trajectory visualisation.
- Point cloud processing.
- COLMAP integration and comparison.
- Reconstruction quality analysis.

The objective is to understand the relationship between image correspondences, camera movement and recovered 3D geometry.

**Technologies:** OpenCV, NumPy, COLMAP, Open3D.

### 5. 6D Object Pose Estimation

Explore object pose estimation for robotics and spatial perception.

6D pose estimation determines the position and orientation of an object relative to a camera or reference coordinate system.

The pose consists of:

- 3D translation: $t = (t_x, t_y, t_z)$
- 3D rotation: $R \in SO(3)$

**Planned capabilities:**
- Object coordinate systems.
- Camera-to-object transformations.
- Rotation representations.
- Translation and orientation estimation.
- Pretrained 6D pose estimation baselines.
- Pose evaluation using benchmark datasets.
- Comparison of estimated and ground-truth poses.

**Datasets to investigate:**
- BOP benchmark datasets.
- YCB-Video.

**Evaluation:** ADD / ADD-S, rotation error and translation error.

### 6. Dataset Engineering & Experiment Management

Develop a reproducible workflow for managing datasets and experiments.

**Planned capabilities:**
- Dataset inspection and validation.
- Annotation consistency checks.
- Reproducible train/validation/test splits.
- Dataset versioning using DVC.
- Experiment configuration management.
- Metrics logging and comparison.
- Model checkpoint management.
- Error analysis and visual reporting.

### 7. Software Engineering & Deployment

Structure the project as maintainable, reusable software rather than a collection of standalone scripts.

**Planned capabilities:**
- Modular Python architecture.
- Reusable computer vision components.
- Configuration-driven experiments.
- Unit and integration testing.
- Docker-based environment.
- GitHub Actions CI.
- Performance benchmarking.
- Visualisation dashboard.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, C++ |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLO |
| Computer Vision | OpenCV |
| Feature Detection | SIFT, ORB |
| Numerical Computing | NumPy, SciPy |
| 3D Reconstruction | COLMAP, Open3D |
| 3D Geometry | Multi-view geometry, triangulation, PnP |
| Evaluation | Scikit-learn, custom evaluation pipelines |
| Dataset Management | DVC |
| Visualisation | Matplotlib, Plotly |
| Software Engineering | Git, GitHub Actions, Docker |
| Testing | Pytest |

*The final stack will reflect the tools actually used in the completed implementation.*

## Dataset Strategy

Different tasks require different datasets and evaluation protocols.

| Task | Dataset |
|---|---|
| Object detection and segmentation | COCO128-Seg for initial experiments |
| Object detection and segmentation evaluation | COCO or a suitable task-specific dataset |
| Camera calibration | Custom checkerboard images |
| Feature matching | Custom multi-view scene images |
| 3D reconstruction | Custom image sequences |
| 6D pose estimation | BOP / YCB-Video |

Datasets are kept separate from source code. Dataset preparation, annotation formats and train/validation/test splits are documented to support reproducibility.

## Repository Structure

```text
robotic-object-perception/
│
├── configs/
│   ├── dataset.yaml
│   ├── model.yaml
│   └── experiment.yaml
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py
│   │   ├── split_dataset.py
│   │   └── visualize_annotations.py
│   │
│   ├── detection/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── evaluate.py
│   │
│   ├── segmentation/
│   │   ├── train_segmentation.py
│   │   └── evaluate_segmentation.py
│   │
│   ├── geometry/
│   │   ├── calibrate_camera.py
│   │   ├── estimate_checkerboard_pose.py
│   │   ├── feature_matching_sift.py
│   │   ├── feature_matching_orb.py
│   │   ├── fundamental_matrix.py
│   │   ├── essential_matrix.py
│   │   └── triangulation.py
│   │
│   ├── reconstruction/
│   │   ├── structure_from_motion.py
│   │   └── point_cloud.py
│   │
│   ├── pose/
│   │   ├── estimate_pose.py
│   │   └── evaluate_pose.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── benchmark.py
│   │
│   └── utils/
│       ├── visualization.py
│       └── config.py
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_model_analysis.ipynb
│   └── 03_3d_visualization.ipynb
│
├── tests/
│
├── outputs/
│   ├── visualizations/
│   ├── experiments/
│   └── reports/
│
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/robotic-object-perception.git

cd robotic-object-perception
```

### 2. Create a Python environment

```bash
conda create -n robotics python=3.10 -y

conda activate robotics
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and prepare datasets

Follow the dataset-specific instructions in `datasets/README.md`.

Raw datasets and large model checkpoints are not stored directly in the Git repository.

## Running the Pipeline

### Object detection and segmentation

```bash
python src/detection/train.py
```

### Camera calibration

```bash
python src/geometry/calibrate_camera.py
```

### Feature matching

```bash
python src/geometry/feature_matching_sift.py
```

### Fundamental Matrix estimation

```bash
python src/geometry/fundamental_matrix.py
```

### Essential Matrix and camera pose

```bash
python src/geometry/essential_matrix.py
```

### 3D reconstruction

```bash
python src/reconstruction/structure_from_motion.py
```

*Commands will be updated to match the final implementation and configuration interface.*

## Evaluation & Results

All experiments will be evaluated using appropriate metrics for each task.

| Module | Evaluation metrics |
|---|---|
| Object detection | Precision, Recall, F1, mAP50, mAP50-95 |
| Instance segmentation | Mask Precision, Mask Recall, Mask mAP, Mask IoU |
| Camera calibration | RMS reprojection error (pixels) |
| Feature matching | Number of matches, inlier ratio |
| Multi-view geometry | Epipolar/reprojection error |
| 3D reconstruction | Reprojection error, point cloud quality |
| 6D pose estimation | ADD / ADD-S, rotation and translation error |
| System performance | Inference latency, throughput |

### Final Experimental Results

Results will be added after the complete experiments have been executed.

| Experiment | Model / Method | Result |
|---|---|---|
| Baseline segmentation | YOLO11n-seg | TBD |
| Fine-tuned segmentation | YOLO11n-seg | TBD |
| Augmentation experiment | YOLO11n-seg | TBD |
| Camera calibration | OpenCV | TBD |
| Feature matching | SIFT / ORB | TBD |
| Fundamental Matrix | RANSAC | TBD |
| 3D reconstruction | SfM | TBD |
| 6D pose estimation | Selected baseline | TBD |

## Engineering Considerations

The project emphasises more than model accuracy.

Particular attention is given to:

- Separating training, validation and test data.
- Avoiding data leakage.
- Understanding model failure cases.
- Evaluating predictions against ground truth.
- Comparing models under consistent experimental conditions.
- Managing computational resources.
- Recording configurations and experiment results.
- Building reusable and testable modules.

## Future Improvements

Potential extensions include:

- Real-time object perception from video.
- Multi-object tracking.
- Sensor fusion with RGB-D, LiDAR or IMU data.
- ROS 2 integration.
- Robotic grasping and manipulation.
- Differentiable rendering and inverse rendering.
- Learning-based 6D pose estimation.
- Deployment on embedded or edge devices.

## Learning Outcomes

This project is intended to demonstrate practical understanding of:

- Deep learning for object perception.
- Classical computer vision algorithms.
- Camera calibration and geometric transformations.
- Feature-based multi-view geometry.
- Epipolar constraints and robust estimation.
- 3D reconstruction and spatial reasoning.
- Object pose estimation.
- Experiment design and model evaluation.
- Software engineering for computer vision systems.

## Author

**Jerin Paul**

M.Sc. Computer Science – Visual Computing  
University of Siegen, Germany

Areas of interest:
- Computer Vision
- Machine Learning and Deep Learning
- Robotics Perception
- 3D Computer Vision
- Camera and Sensor Systems

[GitHub](https://github.com/j3rinpaul)

---

*This is an evolving research and engineering project. Individual modules are developed, tested and evaluated before being integrated into the complete perception pipeline.*
