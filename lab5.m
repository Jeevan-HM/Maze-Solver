clc; % Clear the command window
clear; % Clear the workspace
close all; % Close all figure windows

% Set the Python environment for MATLAB (ensure correct path is specified)
pyenv('Version', 'C:\\Users\\jeeva\\miniconda3\\envs\\rslab\\python');

% Execute the Python script 'maze.py' and retrieve the 'robot_coordinates_in_mm' variable
data = pyrunfile('maze_solver.py', 'robot_coordinates_in_mm');

% Define the origin offset to convert coordinates from the Python script to the robot's reference frame
origin = [-289 -287 100]; % Offset in millimeters

% Initialize a list to store converted robot coordinates in meters
robot_coordinates_list = [];

% Loop through each item in the Python list 'data'
for i = 1:length(data) 
    % Convert each Python NumPy array to MATLAB double array
    % Apply the origin offset and convert from millimeters to meters
    robot_coordinates_list = [robot_coordinates_list; double((data{i} + origin)/1000)];
end

% Load the URDF file to create a robot model for simulation
robot = importrobot('myCobot_pro.urdf');
robot.DataFormat = 'row'; % Use row format for joint configurations
robot.Gravity = [0, 0, -9.81]; % Set gravity direction (downward along Z-axis)

% Visualize the robot model
figure;
show(robot); % Display the robot's initial position
title('MyCobot Pro 600 Simulation');
hold on;

% Plot the waypoints as a 3D trajectory (ensure coordinates are Nx3)
plot3(robot_coordinates_list(:,1), robot_coordinates_list(:,2), robot_coordinates_list(:,3), 'ro--', 'LineWidth', 2);
xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
grid on;
hold on;

% Create an inverse kinematics (IK) solver for the robot
ik = inverseKinematics('RigidBodyTree', robot);

% Set weights for the IK solver (priority for position and orientation)
weights = [1, 1, 1, 1, 1, 1];

% Retrieve the name of the robot's end-effector
endEffector = robot.BodyNames{end};

% Define the desired orientation of the end-effector as a quaternion
targetOrientation = eul2quat(deg2rad([0, 0, 180])); % Euler angles (degrees) converted to quaternion

% Initialize the robot's joint configuration at the home position
config = homeConfiguration(robot);

% Initialize a matrix to store joint configurations for each waypoint
jointConfigurations = zeros(size(robot_coordinates_list, 1), numel(config));

% Loop through each waypoint to compute the robot's motion
for i = 1:size(robot_coordinates_list, 1)
    % Define the target pose as a transformation matrix
    targetPose = trvec2tform(robot_coordinates_list(i, :)); % Convert XYZ coordinates to transformation matrix
    targetPose(1:3, 1:3) = quat2rotm(targetOrientation);    % Add the desired orientation

    % Solve the inverse kinematics problem to find joint configurations
    [config, solInfo] = ik(endEffector, targetPose, weights, config);

    % Check if the IK solution was successful
    if solInfo.Status == "success"
        % Store the joint configuration (converted to degrees)
        jointConfigurations(i, :) = rad2deg([config]);

        % Update the robot's visualization with the new joint configuration
        show(robot, config, 'PreservePlot', false);
        drawnow;

        % Display the joint configuration for the current waypoint
        fprintf('Waypoint %d joint configuration: ', i);
        fprintf('%.4f ,', jointConfigurations(i, :));
        fprintf('\n'); % Newline for better readability
    else
        % Log a warning if the IK solution fails for the current waypoint
        warning('Inverse Kinematics solution failed for waypoint %d', i);
    end

    % Optional: Pause for visualization (uncomment to slow down the animation)
    % pause(0.5);
end

% Finalize the simulation with a title update
title('Simulation Complete');

% Save the computed joint configurations to a CSV file
csvwrite('jointConfigurations.csv', jointConfigurations);

% Optionally, run a Python script for TCP control using the generated joint configurations
pyrunfile('tcp_control.py');
