import argparse
import os
import pinocchio as pin


def print_urdf_joint_and_link_names(urdf_file):
    """Load the URDF file and print all joint and link names."""
    if not os.path.isfile(urdf_file):
        print(f"File {urdf_file} not found.")
        return

    # Create the model
    model = pin.buildModelFromUrdf(urdf_file)

    # Print joint information
    print(f"Number of joints: {model.njoints}")
    print("Joint IDs and names:")
    for joint_id in range(model.njoints):
        joint_name = model.names[joint_id]
        print(f"  Joint ID {joint_id}: {joint_name}")

    # Print link information
    print(f"\nNumber of frames (links): {model.nframes}")
    print("Frame IDs and names:")
    for frame_id in range(model.nframes):
        frame_name = model.frames[frame_id].name
        print(f"  Frame ID {frame_id}: {frame_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inspect joints and links in a robot URDF"
    )
    parser.add_argument(
        "--urdf", required=True, help="Path to the extracted robot URDF file"
    )
    args = parser.parse_args()

    urdf_file_path = os.path.abspath(args.urdf)
    print_urdf_joint_and_link_names(urdf_file_path)
