# My Robot Package

The competition robot has two drive wheels, a caster, a front camera for driving, and left and right cameras for reading clues.

Edit the three sensors in `my_robot_pkg/urdf/mobile_base_gazebo.xacro` and the front camera mount in `my_robot_pkg/urdf/my_robot.urdf.xacro` from the team repository root. The nested workspace path `2026_competition_ws/src/my_robot_pkg` links to this same package.

The package also contains a launch file for visualizing the robot in RViz.

This robot will be used in combination with the ENPH 353 competition package (for example the [2026 competition package](https://github.com/ENPH353/2026_competition).)
