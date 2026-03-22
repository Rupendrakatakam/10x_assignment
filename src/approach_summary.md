# Perception Assignment Solution
**Candidate:** Rupendra Katakam  
**Date:** 2026-02-08

## Approach
1. **ROS2 Bag Reading**: Used `rosbag2_py` to read 7 depth frames with proper CDR deserialization
2. **Depth Conversion**: Handled `16UC1` encoding (mm) → meters conversion
3. **3D Reconstruction**: Pinhole camera model (fx=fy=525px) to convert depth → point cloud
4. **Plane Segmentation**: RANSAC plane fitting to isolate largest cuboid face per frame
5. **Normal Orientation**: Consistently oriented toward camera (+Z direction) using geometric constraint
6. **Area Estimation**: Visible area = inlier count × pixel footprint at mean depth
7. **Axis Computation**: Rotation axis = direction of minimal variance across face normals (SVD)
8. **Visualization**: 3D rendering of point clouds with segmented faces and normal vectors (optional)

## Geometric Insight
During rotation about a fixed axis, face normals trace a cone. The cone's symmetry axis equals the rotation axis, computed as the eigenvector corresponding to the smallest eigenvalue of the normal covariance matrix.

## Results
Rotation axis (unit vector, camera frame):  
[-0.9992, 0.0325, 0.0221]

## Visualization
Visualizations generated in ./visualizations/ directory
- Gray points: Full point cloud (background + cuboid)
- Red points: Segmented largest face (RANSAC inliers)
- Blue arrow: Surface normal vector (oriented toward camera)
