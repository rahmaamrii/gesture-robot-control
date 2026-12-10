# Hand-gesture control of a Kinova Gen3 arm with a skeleton-based GNN

Real-time demo: the **Kinova Vision** RGB-D camera on the robot's wrist sees the user's hands, **MediaPipe** finds 21 landmarks per hand, the depth image lifts them to 3D, and a **physics-informed spatio-temporal graph neural network (PI-ST-GNN)** trained on the **VR-GD** dataset classifies the gesture. A recognised gesture is turned into a small two-joint motion of the arm, which then returns to its camera pose.

![Live window: two hands tracked, G37 recognised and sent to the robot](docs/live_g37.jpg)

| Live window (gesture → command) | The arm |
|---|---|
| ![demo](docs/demo_live.gif) | ![robot](docs/robot_side.jpg) |

> **Status: research prototype / proof of concept.** The gesture model was trained on Leap Motion data (VR-GD). Here it runs, without retraining, on a different sensor and hand tracker. Recognition on this camera has **not been benchmarked yet**. See [Limitations](#limitations).

---

## How it works

```mermaid
flowchart LR
    A["Kinova Vision<br/>colour 1280x720 + depth"] --> B["MediaPipe HandLandmarker<br/>21 landmarks / hand"]
    B --> C["Depth lookup + back-projection<br/>3D points in mm"]
    C --> D["Camera frame → virtual head-mounted<br/>Leap frame (VR-GD axes)"]
    D --> E["42-node hand graph<br/>2 hands × (wrist + 20 bone starts), mask"]
    E --> F["Segmentation<br/>start on motion, end after 1.5 s still"]
    F --> G["PI-ST-GNN<br/>46 VR-GD classes, T = 40"]
    G --> H["Safety gate<br/>confidence, command list"]
    H -->|/gesture_cmd| I["robot_gesture_exec.py<br/>Kortex API, joint-speed moves"]
    I -->|/robot_busy| F
```

1. **3D hands** (`hand3d_node.py`): colour and depth-registered images are synchronised; each landmark gets the median depth of a 9×9 window (150–2000 mm) and is back-projected with the camera intrinsics read from the arm (`read_intrinsics.py`).
2. **Coordinate conversion** (`to_vrgd.py`, same maths inside `rt_gesture.py`): the camera faces the user and looks down (~65°). Points are moved into the frame of a virtual head-mounted Leap Motion, as in VR-GD (+x = user's left, +y = forward, +z = down), pitched towards the hands, with the hands placed at the VR-GD mean distance (368 mm). Hand identity is tracked by position.
3. **Graph** (42 nodes): for each hand the wrist and the start points of the Metacarpal, Proximal, Intermediate and Distal bones of the 5 fingers (VR-GD `preprocessing.py` order); missing nodes are zero with a validity mask.
4. **Segmentation** (`rt_gesture.py`): waits while the hands are still, collects the whole movement (plus 0.5 s before), and classifies it once the hands have been still for 1.5 s (max 8 s), resampled to 40 frames.
5. **Command** (`rt_gesture.py --send ...`): publishes `std_msgs/String` on `/gesture_cmd`; recognition pauses while `/robot_busy` is true.
6. **Robot** (`robot_gesture_exec.py`): moves two joints with joint-speed commands (Kortex API), holds, and returns to the pose it had at start (the camera pose), within ~0.2° in our tests.

## Gesture → robot motion

| Gesture (VR-GD) | Motion (relative to the camera pose, then back) |
|---|---|
| G17 | joint 1 +10°, joint 6 +10° |
| G18 | joint 1 −10°, joint 6 −10° |
| G37 | joint 1 +10°, joint 7 +30° |
| G46 | joint 1 −10°, joint 7 −30° |
| G11 | joint 5 +15°, joint 7 +30° |
| G45 | joint 5 −15°, joint 7 −30° |

Edit `ACTIONS` at the top of `src/robot_gesture_exec.py` to change it. `--scale 0.5` halves every angle.

## Hardware and software

- Kinova Gen3 7-DoF with the Vision module (arm at `192.168.2.123`, PC on `192.168.2.x`)
- Ubuntu 22.04, ROS 2 Humble, [`ros2_kortex_vision`](https://github.com/Kinovarobotics/ros2_kortex_vision)
- Python venv for perception + model (`requirements.txt`), created with `--system-site-packages` so it sees ROS
- Python venv for the Kortex API (`requirements-kortex.txt`, Kinova's `kortex_api` wheel)
- Display: windows are raw video piped to `mpv --vo=x11` (OpenGL windows did not work on our machine)

## Setup

```bash
# 1. camera driver
mkdir -p ~/vision_ws/src && cd ~/vision_ws/src
git clone https://github.com/Kinovarobotics/ros2_kortex_vision.git
cd ~/vision_ws && source /opt/ros/humble/setup.bash && colcon build

# 2. perception / model environment
python3 -m venv --system-site-packages ~/hand_venv
~/hand_venv/bin/pip install -r requirements.txt

# 3. Kortex API environment (download the kortex_api wheel from Kinova first)
python3 -m venv ~/kortex_venv
~/kortex_venv/bin/pip install kortex_api-2.6.0.post3-py3-none-any.whl -r requirements-kortex.txt

# 4. models (not in this repository), see models/README.md
#    models/hand_landmarker.task, models/gesture_physics_vrgd.pt, models/jetson_model.py

# 5. camera intrinsics from the arm (read-only; asks for the arm password)
env -u PYTHONPATH ~/kortex_venv/bin/python src/read_intrinsics.py
```

## Run (3 terminals)

Put the arm in the pose where the camera sees your hands. Close the web app's camera panel.

```bash
# Terminal 1 - camera
source /opt/ros/humble/setup.bash && source ~/vision_ws/install/setup.bash
ros2 launch kinova_vision kinova_vision.launch.py device:=192.168.2.123 depth_registration:=true \
  color_camera_info_url:=file://$PWD/calib/color_1280x720.ini depth_camera_info_url:=file://$PWD/calib/depth_480x270.ini

# Terminal 2 - live recognition window
source /opt/ros/humble/setup.bash && source ~/vision_ws/install/setup.bash
RCUTILS_LOGGING_USE_STDOUT=0 ~/hand_venv/bin/python src/rt_gesture.py --send G11,G17,G18,G37,G45,G46 \
  | mpv --really-quiet --vo=x11 --no-cache --untimed --osc=no --demuxer=rawvideo --demuxer-rawvideo-w=1280 \
    --demuxer-rawvideo-h=360 --demuxer-rawvideo-mp-format=bgr24 --demuxer-rawvideo-fps=10 -

# Terminal 3 - robot (first with --dry-run: reads the pose, never moves)
source /opt/ros/humble/setup.bash
~/kortex_venv/bin/python src/robot_gesture_exec.py --speed-mode --scale 0.5
```

Use: wait for "ready", do **one** gesture, hold still until the bar is full. The arm moves and comes back; the window shows "robot moving: wait", then "get ready...".

Useful options of `rt_gesture.py`: `--thr` (confidence needed to send, default 0.6), `--still`, `--max-len`, `--subset`, `--no-top-check` (also send when the 46-class top differs; less safe). Each classified gesture is saved to `recordings/rt_segments/`.

Offline tools: `hand3d_node.py` (record), `to_vrgd.py` (convert to the VR-GD JSON format), `predict_camera.py`, `eval_camera.py`, `compare_to_class.py`, `check_swipe.py` (compare recordings with the VR-GD test set). Run `predict_camera.py`, `eval_camera.py` and `compare_to_class.py` from inside `models/` (they look for the checkpoint and test file in the current folder), e.g. `cd models && ~/hand_venv/bin/python ../src/predict_camera.py ../recordings/hand3d/<run>/frames_vrgd_facing.json --true G37`.

## Safety

- Moves are small and slow (≤ 15°/s), always relative to the start pose, and the arm returns after each one.
- Joints 2 and 4 (shoulder, elbow) are not used, so the arm does not reach towards the user.
- Ctrl+C in Terminal 3 stops the arm; any error stops command handling until restart. Keep the emergency stop within reach and the workspace clear.
- The model has **no "no gesture" class**: it always outputs a gesture. Keep hands out of view when not gesturing.

## Limitations

- **Domain gap.** Training data: Leap Motion skeletons (VR-GD). Here: an RGB-D camera on the robot, MediaPipe landmarks, depth noise at edges and on thin fingers, approximated metacarpal nodes. The VR-GD test accuracy of the model (offline, Leap data) does **not** transfer to this setup and is not claimed for it.
- **Live behaviour so far** (one 3.5-minute session, 13 commands): two-hand G37 was recognised consistently; one-hand pointing gestures were often confused; in most cases the top class over all 46 classes was a gesture outside the robot set, so commands came from the best of the robot subset. A proper per-gesture evaluation (several users, repetitions) is still to do.
- Large gestures (e.g. G39, a ~30 cm swipe) do not fit the camera's field of view at ~0.5 m.
- Camera pose parameters (`--dist 520 --above 110 --tilt 65`) are estimates.
- On our arm, planned joint trajectories (`ExecuteAction`) were refused (`METHOD_FAILED`); joint-speed mode (`--speed-mode`) works.

## Acknowledgements

VR-GD dataset (https://sites.google.com/site/benkhalifaanouar1/6-datasets#h.nzos3chrzmb2), Google MediaPipe Hand Landmarker, Kinova `ros2_kortex_vision` and Kortex API.
