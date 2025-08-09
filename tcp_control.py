import csv
import time
import socket


def send_set_angles_message(joint_config):
    # Construct the set_angles message with the joint configuration
    message = f"set_angles({', '.join(map(str, joint_config))}, 500)"

    # Replace with the correct IP and port
    SERVER_IP = "192.168.1.159"
    SERVER_PORT = 5001

    # Create a socket connection
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((SERVER_IP, SERVER_PORT))
        s.sendall(message.encode("utf-8"))
        print(f"Sent: {message}")
        # Wait for the robot to process the message (adjust this if needed)
        time.sleep(2)


def main():
    # Open the CSV file and read the joint configurations
    with open("jointConfigurations.csv", mode="r") as file:
        reader = csv.reader(file)

        # Skip the header if present
        # next(reader)  # Uncomment this line if there is a header in your CSV file

        for row in reader:
            # Convert the string values to float
            joint_config = [float(value) for value in row]
            send_set_angles_message(joint_config)


if __name__ == "__main__":
    main()
