# MyCobot Pro 600: Autonomous Maze Solving

**Author:** Jeevan Hebbal Manjunath  
**Institution:** Arizona State University  
**Date:** Dec 12, 2024  
**YouTube:** https://youtu.be/yEy-tx1I1OM
## 📌 Overview
This project demonstrates an **autonomous maze-solving system** using the **MyCobot Pro 600** robotic arm.  
It integrates **image processing**, **robotic kinematics**, **trajectory planning**, and **digital twin simulation** to solve a physical **4x4 maze**.

The robot captures a maze image, computes an optimal solution path using the **A\*** algorithm, validates it in a **MATLAB-based digital twin**, and then executes the path on the physical robot through **TCP socket communication**.

---

## 🎯 Objectives
- Develop an algorithm to solve 4x4 mazes efficiently.
- Convert solution paths into robot-friendly waypoints.
- Validate execution using a digital twin before running on the actual robot.
- Ensure accurate and reliable path execution.

---

## 🛠 Requirements

### **Software**
- **Python** 3.9+ (Miniconda/Anaconda recommended)
- **MATLAB** (for digital twin simulation & inverse kinematics)
- **OpenCV** (image processing)
- **YOLOv8** (maze feature detection & segmentation)
- **URDF Files** (robot modeling & simulation)
- **Socket Programming** support
- **CSV Handling** (for storing joint configurations)

### **Hardware**
- **MyCobot Pro 600** (6-DOF robotic arm)
- **AI Kit Camera** (maze image capture)
- **PC with RTX 4060 GPU** (for training & computation)
- **Ethernet connection** (robot communication)
- **4x4 Plastic Maze Board** (physical maze)
- **Calibration Tools** (workspace & camera alignment)

---

## 🔄 Workflow

### **1. Maze Generation & Solution**
- Generate a **4x4 maze** with predefined entry & exit points.
- Capture maze image using **AI Kit Camera**.
- Annotate images in **Roboflow** and train a **YOLOv8 model**.
- Detect maze features and compute optimal path using **A\***.
- Convert **pixel coordinates → robot workspace coordinates**.

### **2. Digital Twin Simulation**
- Import **URDF model** of MyCobot Pro 600 in MATLAB.
- Compute **inverse kinematics** for each waypoint.
- Validate trajectory execution in simulation.

### **3. Physical Execution**
- Establish **TCP/IP socket connection** to the robot.
- Send **joint angle commands** generated from MATLAB.
- Execute path at speeds between 300–500 units.

---

## 📂 Project Structure
```
mycobot-maze-solver/
│── maze_solver.py          # Python script for YOLO detection & A* pathfinding
│── tcp_control.py          # TCP socket control for robot execution
│── jointConfigurations.csv # Generated joint angles for waypoints
│── myCobot_pro.urdf        # URDF model for MATLAB simulation
│── maze_images/            # Captured maze images
│── annotated_images/       # YOLO-annotated images
│── MATLAB/
│   └── simulate_robot.m    # MATLAB digital twin & IK solver
```

---

## 🚀 Running the Project

### **1. Setup Python Environment**
```bash
conda create -n mycobot python=3.9
conda activate mycobot
pip install opencv-python ultralytics matplotlib numpy
```

### **2. Train YOLOv8 Model**
```bash
yolo detect train data=maze_dataset.yaml model=yolov8n.pt epochs=50 imgsz=640
```

### **3. Run Maze Detection & Path Planning**
```bash
python maze_solver.py
```

### **4. Run MATLAB Digital Twin Simulation**
```matlab
simulate_robot.m
```

### **5. Send Path to Robot**
```bash
python tcp_control.py
```

---

## 📊 Results
- **Accuracy:** Successfully navigates the maze with minimal deviation.
- **Reliability:** Consistent execution after simulation validation.
- **Scalability:** Framework adaptable to larger mazes & different layouts.

---

## 🧠 Key Concepts
- **A\*** Algorithm – Optimal pathfinding in grid-based environments.
- **Inverse Kinematics** – Computing joint angles from Cartesian coordinates.
- **Digital Twin** – Simulating robot behavior before real-world execution.
- **Computer Vision** – Maze detection & segmentation using YOLOv8.

---

## 📜 License
This project is developed as part of the **Robotics and Autonomous Systems (Systems Engineering)** coursework at **Arizona State University**.  

---
