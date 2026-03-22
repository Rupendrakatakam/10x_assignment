# Perception Assignment: Cuboid Rotation Axis Estimation

## Overview
This repository contains a ROS2-native perception pipeline designed to estimate the rotation axis of a cuboid from a sequence of depth frames. The solution performs 3D reconstruction, plane segmentation, and geometric analysis to identify the cuboid's orientation and motion.

**Candidate:** Rupendra Katakam  
**Company:** Origin (formerly 10xConstruction)

---

## 🚀 Key Features
- **ROS2 Native Integration**: Directly reads `.db3` (SQLite3) rosbags using `rosbag2_py` with proper CDR deserialization.
- **3D Reconstruction**: Converts 16-bit depth images (`16UC1`) to metric point clouds using a pinhole camera model.
- **Face Segmentation**: Employs RANSAC plane fitting to isolate the largest visible face of the cuboid in each frame.
- **Rotation Axis Computation**: Uses Singular Value Decomposition (SVD) on face normals to determine the precise axis of rotation.
- **3D Visualization**: Generates rich Open3D-based visualizations showing point clouds, segmented faces, and normal vectors.

---

## 📂 Project Structure
```text
.
├── src/
│   ├── solve_perception.py      # Main solver script
│   ├── depth.db3               # Input ROS2 bag (raw depth data)
│   ├── metadata.yaml           # ROS2 bag metadata
│   ├── approach_summary.md     # Technical summary of the solution
│   ├── face_measurements.csv   # Output: Normals and area per frame
│   ├── rotation_axis.txt       # Output: Final rotation axis vector
│   └── requirements.txt        # Python dependencies
├── perception/                 # Python virtual environment (if applicable)
└── visualizations/             # Generated 3D screenshots (after running)
```

---

## 🛠️ Installation & Setup

1. **Prerequisites**:
   - ROS2 (e.g., Jazzy/Humble)
   - Python 3.10+

2. **Setup Environment**:
   It is recommended to use a virtual environment:
   ```bash
   python3 -m venv perception
   source perception/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r src/requirements.txt
   ```

---

## 🏃 Usage

Run the perception solver from the root directory:

```bash
python3 src/solve_perception.py
```

### Optional Visualization
To generate 3D visualizations and save screenshots to the `visualizations/` folder, use the `--visualize` flag:

```bash
python3 src/solve_perception.py --visualize
```

---

## 📐 Geometric Approach
1. **Depth to Cloud**: Depth pixels are back-projected into 3D space using the camera's intrinsic parameters ($f_x = f_y = 525$).
2. **Plane Fitting**: RANSAC identifies the plane equation $ax + by + cz + d = 0$. The normal vector $(a, b, c)$ is constrained to face the camera.
3. **Axis Identification**: As the cuboid rotates, the sequence of face normals forms a circle on the unit sphere. The rotation axis is the vector most perpendicular to all these normals, computed via the smallest singular value of the normal covariance matrix.

---

## 📊 Results
Upon completion, the script generates:
- **`face_measurements.csv`**: Contains `frame_id`, `normal_angle_deg`, and `visible_area_m2`.
- **`rotation_axis.txt`**: The final unit vector representing the rotation axis in the camera frame.
- **`approach_summary.md`**: A detailed breakdown of the methodology and final results.

---

## 📞 Contact
**Rupendra Katakam**  
Perception Engineer Apprentice Candidate
