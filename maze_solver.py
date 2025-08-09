import heapq
import cv2
import numpy as np
import os
from ultralytics import YOLO
import matplotlib.pyplot as plt
import math


def image_coordinates(image):
    """
    This function calculates the perspective transformation matrix from image coordinates to robot coordinates.

    Parameters:
    image (str): The path to the image file.

    Returns:
    transformation_matrix (numpy.ndarray): The perspective transformation matrix.
    """
    # Extract image dimensions
    image = cv2.imread(image)
    height, width = image.shape[:2]

    # Define the corner pixel coordinates
    top_left = (0, 0)
    top_right = (width - 1, 0)
    bottom_left = (0, height - 1)
    bottom_right = (width - 1, height - 1)

    image_points = np.array(
        [top_left, top_right, bottom_left, bottom_right], dtype=np.float32
    )

    # Define the corresponding robot coordinates
    image_coordinates = [
        [0, 0],
        [640 / 2.28, 0],
        [0, 480 / 2.28],
        [640 / 2.28, 480 / 2.28],
    ]
    robot_points = np.array(
        [
            image_coordinates[0],  # Top-left in robot frame
            image_coordinates[1],  # Top-right in robot frame
            image_coordinates[2],  # Bottom-left in robot frame
            image_coordinates[3],  # Bottom-right in robot frame
        ],
        dtype=np.float32,
    )

    # Compute a perspective transform (or affine if Z is constant)
    transformation_matrix = cv2.getPerspectiveTransform(
        image_points[:, :2], robot_points[:, :2]
    )

    # Display the perspective transformation matrix
    # print("Perspective transformation matrix:", transformation_matrix)

    return transformation_matrix


def map_pixel_to_robot(pixel, transformation_matrix):
    """
    Convert pixel coordinates to robot coordinates using a given transformation matrix.

    Parameters:
    pixel (tuple): A tuple representing the pixel coordinates (x, y).
    transformation_matrix (numpy.ndarray): A 3x3 transformation matrix used to convert pixel coordinates to robot coordinates.

    Returns:
    numpy.ndarray: A 1x3 numpy array representing the robot coordinates (x, y, 1).

    Note:
    The transformation matrix is assumed to be in homogeneous coordinates.
    """
    pixel = np.array(
        [pixel[0], pixel[1], 1], dtype=np.float32
    )  # Homogeneous coordinates
    mapped = np.dot(transformation_matrix, pixel)
    return mapped / mapped[2]  # Normalize by Z (homogeneous scaling factor)


def map_pixel_to_robot(pixel, transformation_matrix):
    """
    Convert pixel coordinates to robot coordinates using a given transformation matrix.

    Parameters:
    pixel (tuple): A tuple representing the pixel coordinates (x, y).
    transformation_matrix (numpy.ndarray): A 3x3 transformation matrix used to convert pixel coordinates to robot coordinates.

    Returns:
    numpy.ndarray: A 1x3 numpy array representing the robot coordinates (x, y, 1).

    """
    pixel = np.array(
        [pixel[0], pixel[1], 1], dtype=np.float32
    )  # Homogeneous coordinates
    mapped = np.dot(transformation_matrix, pixel)
    return mapped / mapped[2]  # Normalize by Z (homogeneous scaling factor)


# A* algorithm with custom cost grid
def astar(start, end, image, image_shape, cost_grid, min_margin):
    """
    A* search algorithm to find the shortest path in a grid-based environment.

    Parameters:
    start (tuple): The starting position (x, y) in the grid.
    end (tuple): The ending position (x, y) in the grid.
    image (numpy.ndarray): The image from which the grid is created.
    image_shape (tuple): The shape of the image (height, width).
    cost_grid (numpy.ndarray): The cost grid representing the obstacles in the grid.
    min_margin (int): The minimum margin around obstacles.

    Returns:
    list: The shortest path from the start to the end position.
    """
    open_list = []
    heapq.heappush(open_list, (0, start))  # (f_cost, position)
    g_costs = {start: 0}  # Cost to reach each point
    came_from = {}  # To reconstruct the path
    f_costs = {start: heuristic(start, end)}  # Estimated total cost

    while open_list:
        _, current = heapq.heappop(open_list)

        # If we reached the exit, reconstruct the path
        if current == end:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()  # Reverse to get path from start to end
            return path

        for dx, dy in neighbors():
            neighbor = (current[0] + dx, current[1] + dy)

            if is_valid(
                neighbor[0], neighbor[1], image, image_shape, cost_grid, min_margin
            ):
                # Apply the custom cost from the cost grid
                tentative_g_cost = (
                    g_costs[current] + cost_grid[neighbor[1], neighbor[0]]
                )  # x, y coordinates

                if neighbor not in g_costs or tentative_g_cost < g_costs[neighbor]:
                    came_from[neighbor] = current
                    g_costs[neighbor] = tentative_g_cost
                    f_costs[neighbor] = tentative_g_cost + heuristic(neighbor, end)
                    heapq.heappush(open_list, (f_costs[neighbor], neighbor))

    return []  # No path found


# Heuristic function for A* (Manhattan distance)
def heuristic(a, b):
    """
    Calculate the heuristic value for the A* algorithm.

    Parameters:
    a (tuple): The current position in the grid.
    b (tuple): The target position in the grid.

    Returns:
    int: The heuristic value, which is the Manhattan distance between the current position and the target position.
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# Check if the position is valid (not an obstacle and not too close to one)
def is_valid(x, y, image, image_shape, cost_grid, min_margin):
    """
    Check if a given pixel coordinate (x, y) is a valid position in the maze.

    Parameters:
    x (int): The x-coordinate of the pixel.
    y (int): The y-coordinate of the pixel.
    image (numpy.ndarray): The grayscale image of the maze.
    image_shape (tuple): The shape of the image (height, width).
    cost_grid (numpy.ndarray): The cost grid representing the maze.
    min_margin (int): The minimum margin for checking if a pixel is too close to an obstacle.

    Returns:
    bool: True if the pixel is a valid position in the maze, False otherwise.
    """
    # Ensure within bounds
    if 0 <= x < image_shape[1] and 0 <= y < image_shape[0]:
        pixel_value = image[y, x]  # Grayscale pixel value at (x, y)
        # Ensure the pixel is not too dark (obstacle) and not too close to an obstacle (based on cost grid)
        if pixel_value > 100:  # Check if it's not a dark obstacle
            # Check if the region around it has a high cost (obstacle)
            for dx in range(-min_margin, min_margin + 1):
                for dy in range(-min_margin, min_margin + 1):
                    if 0 <= x + dx < image_shape[1] and 0 <= y + dy < image_shape[0]:
                        if (
                            cost_grid[y + dy, x + dx] >= 50
                        ):  # Consider a high cost zone as an obstacle
                            return False
            return True
    return False


# Define neighbors for A* (4-way movement)
def neighbors():
    """
    This function returns the possible neighbors for a given pixel in a 4-way movement.

    Parameters:
    None

    Returns:
    list: A list of tuples representing the possible neighbors. Each tuple contains the x and y coordinates of a neighbor.
    """
    return [(-1, 0), (1, 0), (0, -1), (0, 1)]


# Detect start and end centers from the image
def detect_and_get_centers(
    model_pt,
    image_pt,
    confidence_threshold=0.2,
    confidence_thresold_offset=0.7,  # Total Confidence Threshold 0.8
):
    """
    The function `detect_and_get_centers` processes an image using a YOLOv8 model to detect and extract
    information about bounding boxes, centers, and class IDs, and then generates an annotated image with
    additional visualizations.

    :param model_pt: The `model_pt` parameter in the `detect_and_get_centers` function refers to the
    path of the pretrained YOLOv8 model that will be used for object detection. This model will be
    loaded to perform inference on the input image
    :param image_pt: The `image_pt` parameter in the provided function `detect_and_get_centers` is the
    file path to the image that will be processed by the function. This parameter should be a string
    representing the path to the image file on your system
    :param confidence_threshold: The `confidence_threshold` parameter is used to filter out detections
    with confidence scores below a certain threshold. Detections with confidence scores lower than this
    threshold will be ignored in the processing steps. In the provided code, it is set to a default
    value of 0.2
    :param confidence_thresold_offset: The `confidence_thresold_offset` parameter in the
    `detect_and_get_centers` function is used to adjust the total confidence threshold for detecting
    specific objects in the image. It is added to the `confidence_threshold` to set a higher threshold
    for certain detections. In this case, the total confidence threshold
    :return: The function `detect_and_get_centers` returns the following values in this order:
    """

    # Check if the image file exists
    if not os.path.isfile(image_pt):
        print(f"Error: The image file at {image_pt} does not exist.")
        return None, None

    # Load a pretrained YOLOv8 model
    model = YOLO(model_pt)

    # Run inference on the image
    results = model(image_pt, save=True)

    # Get bounding boxes, confidence scores, and class IDs
    boxes = results[0].boxes.xyxy  # [x1, y1, x2, y2] for each detection
    confidences = results[0].boxes.conf  # Confidence scores for each detection
    class_ids = results[0].boxes.cls  # Class IDs for each detection

    # Only process bounding boxes for class_id = 1 (maze)
    maze_class_id = 1

    # Annotated image with bounding boxes
    annotated_image = results[0].plot()

    # Plot the corners of the bounding boxes on the image
    side_length = None  # Initialize side length variable
    for idx, (bbox, confidence, class_id) in enumerate(
        zip(boxes, confidences, class_ids)
    ):
        if (
            class_id == maze_class_id
            and confidence > confidence_threshold + confidence_thresold_offset
        ):
            x1, y1, x2, y2 = map(int, bbox)  # Extract bounding box coordinates

            # Calculate the center of the bounding box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            maze_center = [center_x, center_y]

            corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
            for corner in corners:
                cv2.circle(
                    annotated_image, corner, 5, (255, 0, 0), -1
                )  # Blue for corners
                print(
                    f"Corner pixel location: {corner}"
                )  # Print the pixel location of each corner
            # Calculate the width and height of the rectangle formed by the corners
            width = int(
                math.sqrt(
                    (corners[0][0] - corners[1][0]) ** 2
                    + (corners[0][1] - corners[1][1]) ** 2
                )
            )
            height = int(
                math.sqrt(
                    (corners[0][0] - corners[3][0]) ** 2
                    + (corners[0][1] - corners[2][1]) ** 2
                )
            )
            print(f"Width of the rectangle: {width}")
            print(
                f"Height of the rectangle: {height}"
            )  # Print the pixel location of each corner

    # Define the class IDs for "start" and "end"
    start_class_id = 0  # 'start' is class 0 in your model
    end_class_id = 2  # 'end' is class 2 in your model

    centers = []

    # Iterate through detections and filter by "start" and "end" with confidence > 0.2
    for idx, (bbox, confidence, class_id) in enumerate(
        zip(boxes, confidences, class_ids)
    ):
        if class_id == 1 and confidence > confidence_threshold:
            x1, y1, x2, y2 = map(int, bbox)  # Extract bounding box coordinates

        if (
            class_id == start_class_id or class_id == end_class_id
        ) and confidence > confidence_threshold:
            x1, y1, x2, y2 = map(int, bbox)  # Extract bounding box coordinates

            # Calculate the center of the bounding box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            centers.append((center_x, center_y))

    # Annotated image with bounding boxes
    annotated_image = results[0].plot()

    # Read the original image (without annotations)
    original_image = cv2.imread(image_pt)

    # Convert the original image to grayscale
    grayscale_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)

    # Threshold the grayscale image to create a binary map (dark walls as obstacles)
    _, binary_image = cv2.threshold(grayscale_image, 100, 255, cv2.THRESH_BINARY)

    # Create a custom cost grid based on the binary image
    cost_grid = np.ones_like(binary_image, dtype=float)  # Start with all low cost (1)
    cost_grid[binary_image == 0] = 100  # Assign a high cost for obstacles (dark areas)

    # Apply a penalty for cells near obstacles
    kernel = np.ones((3, 3), np.uint8)  # Small kernel for erosion
    eroded_obstacles = cv2.erode(binary_image, kernel, iterations=1)
    cost_grid[eroded_obstacles == 0] = 50  # Apply medium penalty near obstacles

    return (
        results,
        maze_center,
        centers,
        binary_image,
        cost_grid,
        original_image,
        annotated_image,
    )


# Function to calculate the angle between two vectors
def calculate_angle(v1, v2):
    """
    Calculate the angle between two vectors in 2D space.

    Parameters:
    v1 (numpy.ndarray): A 1D numpy array representing the first vector.
    v2 (numpy.ndarray): A 1D numpy array representing the second vector.

    Returns:
    float: The angle between the two vectors in degrees. The angle is calculated using the dot product and the norms of the vectors.
    """
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    cosine_angle = dot_product / (norm_v1 * norm_v2)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))  # Angle in radians
    return math.degrees(angle)  # Convert to degrees


# Function to find the path_turnings in the path
def find_bends(path, angle_threshold=45):
    """
    This function finds the bends or turns in a given path. A bend is defined as a point in the path where the angle between
    consecutive vectors (calculated from the path points) exceeds a given threshold.

    Parameters:
    path (list): A list of 2D points representing the path. Each point is a tuple of (x, y) coordinates.
    angle_threshold (float): The threshold angle in degrees. If the angle between consecutive vectors exceeds this threshold,
    the point is considered a bend. Default value is 45 degrees.

    Returns:
    path_turnings (list): A list of 2D points representing the bends or turns in the path. Each point is a tuple of (x, y) coordinates.
    """
    path_turnings = [path[0], path[-1]]  # Start and end points
    for i in range(1, len(path) - 1):
        v1 = np.array([path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]])
        v2 = np.array([path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]])
        angle = calculate_angle(v1, v2)
        if angle > angle_threshold:
            path_turnings.append(path[i])
    return path_turnings


def video_capture(camera_index):
    """
    This function captures a frame from a video stream and saves it as an image file.

    Parameters:
    camera_index (int): The index of the camera device to capture the frame from.

    Returns:
    captured_frame (numpy.ndarray): The captured frame as a numpy array. If no frame is captured, it returns None.
    """
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        exit()

    # Variable to store captured frame
    captured_frame = None

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Display the frame
        cv2.imshow("Video Capture", frame)
        # Wait for user input
        key = cv2.waitKey(1) & 0xFF

        # Capture the frame when 'c' is pressed
        if key == ord("c"):
            captured_frame = cv2.rotate(frame, cv2.ROTATE_180)
            captured_frame = cv2.flip(captured_frame, 1)
            cv2.imwrite("image.jpg", captured_frame)
            print("Frame captured!")
            break

        # Quit when 'q' is pressed
        elif key == ord("q"):
            print("Exiting...")
            break

    # Release the video capture and close windows
    cap.release()
    cv2.destroyAllWindows()
    return captured_frame


# Main Example Usage
def center_waypoints_detection(image_path, model_path):
    """
    This function performs the main operations of the maze detection and path planning system.

    Parameters:
    image_path (str): The file path of the image to be processed.
    model_path (str): The file path of the YOLO model to be used for segmentation.

    Returns:
    path_turnings (list): A list of tuples representing the coordinates of the bends or turns in the path.
    maze_center (tuple): A tuple representing the coordinates of the maze center.
    """
    (
        results,
        maze_center,
        centers,
        binary_image,
        cost_grid,
        original_image,
        annotated_image,
    ) = detect_and_get_centers(model_path, image_path)

    if centers and len(centers) == 2:

        start_coords = centers[0]
        end_coords = centers[1]
        path = astar(
            start_coords,
            end_coords,
            binary_image,
            original_image.shape,
            cost_grid,
            min_margin=10,
        )
        path_turnings = find_bends(path, angle_threshold=45)

        # Prepare the figure with a 1x3 subplot layout
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))

        # 1st subplot: Display YOLO Segmentation result
        axs[0].imshow(
            cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        )  # Convert BGR to RGB for correct color display

        # Mark the maze center with a distinct circle (blue in color)
        cv2.circle(
            annotated_image, (maze_center[0], maze_center[1]), 10, (0, 0, 255), -1
        )  # Red circle for maze center
        axs[0].set_title("YOLO Segmentation with Maze Center")
        axs[0].axis("off")  # Hide axes

        # 2nd subplot: Display Path Finding result
        if path:
            # Create a copy of the original image to draw the path
            path_image = original_image.copy()
            for x, y in path:
                cv2.circle(
                    path_image, (x, y), 1, (0, 255, 0), -1
                )  # Green for path points

            # Mark the maze center with a distinct circle (blue in color)
            cv2.circle(
                path_image, (maze_center[0], maze_center[1]), 10, (0, 0, 255), -1
            )  # Red circle for maze center

            axs[1].imshow(cv2.cvtColor(path_image, cv2.COLOR_BGR2RGB))
            axs[1].set_title("Path Finding with Maze Center")
        else:
            axs[1].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
            axs[1].set_title("Path Finding (No Path)")
        axs[1].axis("off")  # Hide axes

        # 3rd subplot: Display Path Finding with path_turnings (Red points only)
        if path:
            # Create a copy of the original image to draw the path (same as the second subplot)
            path_with_bends_image = original_image.copy()

            # Draw the path in green
            for x, y in path:
                cv2.circle(
                    path_with_bends_image, (x, y), 1, (0, 255, 0), -1
                )  # Green for path points

            # Draw the path_turnings in red (overlaid on the path image)
            if path_turnings:
                for x, y in path_turnings:
                    cv2.circle(
                        path_with_bends_image, (x, y), 5, (0, 0, 255), -1
                    )  # Red for path_turnings

            # Mark the maze center with a distinct circle (blue in color)
            cv2.circle(
                path_with_bends_image,
                (maze_center[0], maze_center[1]),
                10,
                (0, 0, 255),
                -1,
            )  # Red circle for maze center

            axs[2].imshow(cv2.cvtColor(path_with_bends_image, cv2.COLOR_BGR2RGB))
            axs[2].set_title("Path with path_turnings and Maze Center")
        else:
            axs[2].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
            axs[2].set_title("Path with path_turnings (No Path)")
        axs[2].axis("off")  # Hide axes

        # Adjust layout for better spacing between subplots
        plt.tight_layout()

        # Save the plot as a single image
        plot_path = "detected_image.jpg"
        plt.savefig(plot_path, bbox_inches="tight", dpi=300)
        print(f"Plot saved as {plot_path}")

        # Display the subplot figure
        plt.show()

        # Return bend coordinates
        return path_turnings, maze_center
    else:
        print("Error: Could not detect both 'start' and 'end' markers.")
        return []


# Call the main function with your image and model paths


"""
This function is the main entry point of the maze detection and path planning system.
It captures a frame from a video stream, processes the image to detect the maze center and path turnings,
and converts the pixel coordinates of the path turnings to robot coordinates.

Parameters:
None

Returns:
None
"""
model_path = "best.pt"

# image = video_capture(1)
file_path = "images/captured_image_1.jpg"

path_turnings, maze_center = center_waypoints_detection(file_path, model_path)

transformation_matrix = image_coordinates(file_path)

robot_path_turnings = [
    map_pixel_to_robot(turning, transformation_matrix) for turning in path_turnings
]

adjusted_robot_path_turnings = []
width_offset = maze_center[0] / 2.28
height_offset = maze_center[1] / 2.28
for pos in robot_path_turnings:
    adjusted_pos = np.array(([pos[0] - width_offset, pos[1] - height_offset, pos[2]]))
    adjusted_robot_path_turnings.append(adjusted_pos)

if len(adjusted_robot_path_turnings) > 1:
    adjusted_robot_path_turnings.append(adjusted_robot_path_turnings.pop(1))
    robot_coordinates_in_mm = adjusted_robot_path_turnings

if path_turnings:
    print("Maze Center: ", np.array(maze_center))
    print("Robot Coordinates (adjusted): ", robot_coordinates_in_mm)
    print("Detected turnings in the path (in pixel coordinates):", path_turnings)
else:
    print("No path_turnings detected.")
