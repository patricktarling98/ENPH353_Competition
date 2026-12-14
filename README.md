# ENPH 353 competition · Team Seven

The robot drives from its front camera using a PyTorch model. A separate TensorFlow model reads clue boards from the two side cameras. `competition_controller.py` starts the driver, bridges the side cameras, and submits predictions to the score tracker.

## Get the competition code

Use Ubuntu 24.04 with ROS 2 Jazzy, Gazebo Harmonic and the [course simulator prerequisites](https://github.com/ENPH353/2026_competition/tree/30a5a0f7ee751f8f55ca798235daeaacaeaa411a). The commands below use the course machine's ROS packages and two Python environments.

```bash
git clone --branch started_IM --recurse-submodules https://github.com/patricktarling98/ENPH353_Competition.git
cd ENPH353_Competition
```

For an existing checkout of `started_IM`, run these commands from the repository root after pulling changes.

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

The simulator and time trials are pinned submodules. The time-trials commit comes from this repository's `main` history. The link at `2026_competition_ws/src/my_robot_pkg` points to the team's robot description in the repository root. Keep that link intact so the simulator uses all three cameras.

## Build and launch the simulator

Start in the repository root. Package discovery should list seven packages, including `my_robot_pkg` and `my_robot_bringup`.

```bash
source /opt/ros/jazzy/setup.bash
cd 2026_competition_ws
colcon list --base-paths src
colcon build --base-paths src --symlink-install
source install/setup.bash
ros2 launch my_robot_bringup my_robot.launch.py
```

## Run the controller

Open a second terminal in the repository root. Both Python environments need access to the ROS Python packages, including `rclpy` and `cv_bridge`. Use the ROS system Python with access to system site packages. The clue reader needs TensorFlow with Keras, OpenCV and NumPy. The driver needs PyTorch, Pillow and NumPy.

Set the interpreter paths below to match your machine. The first two Python commands check imports before starting the controller.

```bash
source /opt/ros/jazzy/setup.bash
source 2026_competition_ws/install/setup.bash
export DAGGER_PYTHON="$HOME/.venvs/dagger/bin/python"
READER_PYTHON="$HOME/.venvs/clue-reader/bin/python"
"$DAGGER_PYTHON" -c 'import rclpy, cv_bridge, torch, numpy, PIL'
"$READER_PYTHON" -c 'import rclpy, cv_bridge, cv2, numpy; from tensorflow import keras'
"$READER_PYTHON" competition_controller.py
```

If your working PyTorch environment is `~/robot_env`, set `DAGGER_PYTHON="$HOME/robot_env/bin/python"` before running the checks. The controller waits for the simulation clock, both side cameras, drive predictions and the score tracker before starting the timer. Look for `Round started.` in the controller terminal.

## Files used during a round

| Component | Path from the repository root |
| --- | --- |
| Driving node | `2026_competition_ws/driving/driving_node.py` |
| Driving weights | `2026_competition_ws/driving/dagger6ep2.pth` |
| Clue reader | `clue_reader/clue_reader_module/` |
| Character model | `clue_reader/clue_reader_module/identify_characters_(cnn).keras` |
| Camera definitions | `my_robot_pkg/urdf/mobile_base_gazebo.xacro` |

The older time-trials node is a separate test. After sourcing the workspace, run it with `ros2 run time_trials_pkg time_trials` in a separate simulator session. It publishes its own velocity commands.
