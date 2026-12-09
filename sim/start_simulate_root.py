import argparse
import os
import subprocess
import sys

def list_robot_names(base_directory):
    try:
        # List all subdirectories under the resources directory
        robot_names = [name for name in os.listdir(base_directory) if os.path.isdir(os.path.join(base_directory, name))]
        # Remove the 'terrain' or 'terrains' directory
        robot_names = [name for name in robot_names if name.lower() != 'terrains']
        robot_names.sort()  # Return the robot names in sorted order
        return robot_names
    except Exception as e:
        print("Error listing robot names:", e)
        return []

def list_terrain_names(base_directory):
    try:
        # List terrain XML files in the resources directory
        terrain_names = [name for name in os.listdir(base_directory) if name.endswith('.xml')]
        terrain_names.sort()  # Return the terrain names in sorted order
        return terrain_names
    except Exception as e:
        print("Error listing terrain names:", e)
        return []

def start_viewer(resources_directory=None, terrains_directory=None):
    # Set the target directory and its subdirectories
    base_viewer_directory = os.path.abspath(os.path.join(os.path.dirname(__file__), 'mujoco'))
    resources_directory = os.path.abspath(resources_directory or '/usr/local/resources')
    terrains_directory = os.path.abspath(terrains_directory or '/usr/local/terrains')
    viewer_path = os.path.join(base_viewer_directory, 'viewer.py')  # Full viewer script path

    # List available robot names
    robot_names = list_robot_names(resources_directory)
    if robot_names:
        print("\033[31mAvailable robot names: \033[0m")
        for idx, name in enumerate(robot_names):
            print(f"\033[31m{idx}: {name}\033[0m")  # Red terminal text
    else:
        print("No robot names found.")
        return

    # Select the robot by entering its index
    robot_name_input = input("Enter the index of the robot to start: ")

    # Process the numeric selection
    if robot_name_input.isdigit():
        index = int(robot_name_input)
        if 0 <= index < len(robot_names):
            robot_name = robot_names[index]
        else:
            print("Invalid selection. Enter a valid index.")
            return
    else:
        print("Invalid input. Enter a numeric index.")
        return

    xml_path = os.path.join(resources_directory, robot_name, 'mjcf', 'main.xml')

    # List available terrain names
    terrain_names = list_terrain_names(terrains_directory)
    if terrain_names:
        print("\033[31mAvailable terrain names: \033[0m")
        for idx, name in enumerate(terrain_names):
            print(f"\033[31m{idx}: {name[:-4].upper()}\033[0m")  # Red terminal text
    else:
        print("No terrain names found.")
        return

    # Select the terrain by entering its index
    terrain_name_input = input("Enter the index of the terrain to start: ")

    # Process the numeric selection
    if terrain_name_input.isdigit():
        index = int(terrain_name_input)
        if 0 <= index < len(terrain_names):
            terrain_name = terrain_names[index]
        else:
            print("Invalid selection. Enter a valid index.")
            return
    else:
        print("Invalid input. Enter a numeric index.")
        return
    terrain_path = os.path.join(terrains_directory, terrain_name)

    # Verify required paths
    if not os.path.exists(viewer_path):
        print("Viewer script not found at:", viewer_path)
        return

    if not os.path.exists(xml_path):
        print("XML file not found at:", xml_path)
        return
    if not os.path.exists(terrain_path):
        print("XML file not found at:", terrain_path)
        return

    try:
        # Ensure Python 3 is used to run viewer.py
        # Use the active environment (for example, (aurora)) rather than hardcoding
        # system Python, which does not see packages installed in that environment.
        # Use an interpreter that actually has the MuJoCo viewer dependencies.
        candidates = [sys.executable]
        conda_prefix = os.environ.get('CONDA_PREFIX')
        if conda_prefix:
            candidates.append(os.path.join(conda_prefix, 'bin', 'python'))
        candidates.extend([
            '/home/edoardo-cavallotti/miniconda3/envs/aurora/bin/python',
            '/usr/bin/python3',
        ])

        python_executable = None
        for candidate in dict.fromkeys(candidates):
            if not os.path.isfile(candidate):
                continue
            probe = subprocess.run(
                [candidate, '-c', 'import glfw, mujoco'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if probe.returncode == 0:
                python_executable = candidate
                break

        if python_executable is None:
            print("No Python environment with glfw and mujoco was found.")
            return

        print("Starting viewer with:", python_executable)

        process = subprocess.Popen(
            [python_executable, viewer_path, '--mjcf', xml_path, '--terrain', terrain_path],
            stdin=subprocess.DEVNULL,
            stdout=open('/tmp/fourier_viewer.out', 'a'),
            stderr=open('/tmp/fourier_viewer.err', 'a'),
            start_new_session=True,
        )

        print("Viewer started with PID:", process.pid)

        # Do not pipe stdout/stderr or inherit launcher stdin: blocking pipe
        # reads can make the launcher report or treat a still-running GUI incorrectly.
        return

    except Exception as e:
        print("Error starting viewer:", e)
        if 'utf-8' in str(e):
            print("Output may contain non-UTF-8 characters.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the MuJoCo robot viewer")
    parser.add_argument(
        "--resources",
        default="/usr/local/resources",
        help="Directory containing extracted robot resource folders",
    )
    parser.add_argument(
        "--terrains",
        default="/usr/local/terrains",
        help="Directory containing extracted terrain XML files",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.resources):
        parser.error(f"Resources directory not found: {args.resources}")
    if not os.path.isdir(args.terrains):
        parser.error(f"Terrains directory not found: {args.terrains}")

    start_viewer(args.resources, args.terrains)
