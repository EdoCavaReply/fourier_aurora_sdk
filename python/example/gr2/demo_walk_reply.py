# ============================================================
# In this demo, a joystick is required to control the walking direction and velocity
# ============================================================

import argparse
import os
import sys
import threading
import time

import numpy
import pygame
import torch
from ischedule import run_loop, schedule

from fourier_aurora_client import AuroraClient


class GR2WalkDemo:
    CONTROL_FREQUENCY = 50
    CONTROL_PERIOD = 1.0 / CONTROL_FREQUENCY
    GAIT_PERIOD = 0.8

    ROBOT_NUM_OF_JOINTS = 29
    POLICY_CONTROL_NUM_OF_JOINTS = 12
    POLICY_CONTROL_INDEX_OF_JOINTS = numpy.array([
        0, 1, 2, 3, 4, 5,  # left leg
        6, 7, 8, 9, 10, 11,  # right leg
    ])

    DEFAULT_JOINT_POSITION = numpy.array([
        # left leg
        -0.1309, 0.0, 0.2618, 0.2618, -0.1309, 0,
        # right leg
        -0.1309, 0.0, 0.2618, 0.2618, -0.1309, 0,
    ])

    GRAVITY_VECTOR = numpy.array([0.0, 0.0, -1.0])

    ACTION_MIN = numpy.array([
        -2.6180, -0.5934, -0.6981, -0.0873, -0.7854, -0.38397,
        -2.6180, -1.5708, -1.5708, -0.0873, -0.7854, -0.38397,
    ])
    ACTION_MAX = numpy.array([
        2.6180, 1.5708, 1.5708, 2.3562, 0.7854, 0.38397,
        2.6180, 0.5934, 0.6981, 2.3562, 0.7854, 0.38397,
    ])

    def __init__(self, policy_file_path):
        self.policy_file_path = policy_file_path
        self.client = AuroraClient.get_instance(domain_id=123, robot_name="gr2")
        time.sleep(1)

        self.policy_model = None
        self.policy_action = None
        self.obs_buf_stack = None

        self.joystick = None
        self.axis_left = (0.0, 0.0)
        self.axis_right = (0.0, 0.0)
        self.commands_filtered = numpy.array([0.0, 0.0, 0.0])

        self.stop_event = threading.Event()
        self.thread_joystick_listener = None
        self.step_count = 0

    def reset(self):
        self.policy_action = None
        self.obs_buf_stack = None
        self.commands_filtered.fill(0.0)
        self.step_count = 0

    def initialize_joystick(self):
        pygame.init()
        pygame.joystick.init()

        joystick_count = pygame.joystick.get_count()
        if joystick_count == 0:
            print("❌ Error: A joystick is required")
            pygame.quit()
            self.client.close()
            raise RuntimeError("No joystick detected")

        print(f"✅ Detected {joystick_count} joystick(s)")
        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

        self.thread_joystick_listener = threading.Thread(
            target=self.joystick_listener,
            daemon=True,
        )
        self.thread_joystick_listener.start()

    def joystick_listener(self):
        while not self.stop_event.is_set():
            pygame.event.get()

            self.axis_left = (
                self.joystick.get_axis(0),
                self.joystick.get_axis(1),
            )
            self.axis_right = (
                self.joystick.get_axis(3),
                0,
            )

            time.sleep(self.CONTROL_PERIOD)

    def configure_motor_pd(self):
        kp_config = {
            "left_leg": [300, 200, 200, 300, 40, 40],
            "right_leg": [300, 200, 200, 300, 40, 40],
            "waist": [300],
            "head": [20, 20],
            "left_manipulator": [90, 90, 60, 60, 40, 20, 20],
            "right_manipulator": [90, 90, 60, 60, 40, 20, 20],
        }
        kd_config = {
            "left_leg": [6, 5, 5, 6, 2, 2],
            "right_leg": [6, 5, 5, 6, 2, 2],
            "waist": [6],
            "head": [2.5, 2.5],
            "left_manipulator": [10, 10, 5, 5, 2.5, 2.5, 2.5],
            "right_manipulator": [10, 10, 5, 5, 2.5, 2.5, 2.5],
        }
        self.client.set_motor_cfg_pd(kp_config, kd_config)

    def shutdown(self):
        self.stop_event.set()
        if self.thread_joystick_listener is not None:
            self.thread_joystick_listener.join(timeout=1.0)

        try:
            self.client.set_fsm_state(2)
        except Exception:
            pass

        pygame.quit()
        self.client.close()

    @staticmethod
    def torch_quat_rotate_inverse(q, v):
        """
        Rotate a vector (tensor) by the inverse of a quaternion (tensor).

        :param q: Quaternion tensor [x, y, z, w], shape [N, 4].
        :param v: Vector tensor [x, y, z], shape [N, 3].
        """
        q_w = q[:, -1:]
        q_vec = q[:, :3]

        q_vec_dot_v = torch.bmm(
            q_vec.view(-1, 1, 3),
            v.view(-1, 3, 1),
        ).squeeze(-1)
        q_vec_cross_v = torch.cross(q_vec, v, dim=-1)

        a = v * (2.0 * q_w ** 2 - 1.0)
        b = q_vec_cross_v * q_w * 2.0
        c = q_vec * q_vec_dot_v * 2.0

        return a - b + c

    def compute_gait_phase(self, period=None):
        if period is None:
            period = self.GAIT_PERIOD

        global_phase = torch.tensor(
            (self.step_count * self.CONTROL_PERIOD) % period / period,
            dtype=torch.float32,
        )
        phase = torch.tensor([
            torch.sin(global_phase * torch.pi * 2.0),
            torch.cos(global_phase * torch.pi * 2.0),
        ], dtype=torch.float32)

        self.step_count += 1
        return phase.unsqueeze(0)

    def algorithm(self):
        # 1. Obtain robot states
        imu_measured_quat = self.client.get_base_data("quat_xyzw")
        imu_measured_angular_velocity = self.client.get_base_data("omega_B")

        joint_measured_position = []
        joint_measured_velocity = []
        for name in ("left_leg", "right_leg", "waist"):
            joint_measured_position.append(
                self.client.get_group_state(name, "position")
            )
            joint_measured_velocity.append(
                self.client.get_group_state(name, "velocity")
            )

        joint_measured_position = numpy.concatenate(joint_measured_position)
        joint_measured_velocity = numpy.concatenate(joint_measured_velocity)

        # 2. Construct velocity commands
        commands_safety_ratio = 0.5
        command_linear_velocity_x_range = torch.tensor(
            numpy.array([[-0.80, 0.80]])
        ) * commands_safety_ratio
        command_linear_velocity_y_range = torch.tensor(
            numpy.array([[-1, 1]])
        ) * commands_safety_ratio
        command_angular_velocity_yaw_range = torch.tensor(
            numpy.array([[-1.50, 1.50]])
        ) * commands_safety_ratio

        commands_norm = numpy.array([
            -1 * self.axis_left[1],
            -1 * self.axis_left[0],
            -1 * self.axis_right[0],
        ])

        commands = numpy.array([
            commands_norm[0] * numpy.abs(command_linear_velocity_x_range[0, 1].numpy())
            if commands_norm[0] >= 0
            else commands_norm[0] * numpy.abs(command_linear_velocity_x_range[0, 0].numpy()),

            commands_norm[1] * numpy.abs(command_linear_velocity_y_range[0, 1].numpy())
            if commands_norm[1] >= 0
            else commands_norm[1] * numpy.abs(command_linear_velocity_y_range[0, 0].numpy()),

            commands_norm[2] * numpy.abs(command_angular_velocity_yaw_range[0, 1].numpy())
            if commands_norm[2] >= 0
            else commands_norm[2] * numpy.abs(command_angular_velocity_yaw_range[0, 0].numpy()),
        ])

        alpha_x = 0.98
        alpha_y = 0.4
        alpha_yaw = 0.0

        self.commands_filtered[0] = (
            self.commands_filtered[0] * alpha_x + commands[0] * (1 - alpha_x)
        )
        self.commands_filtered[1] = (
            self.commands_filtered[1] * alpha_y + commands[1] * (1 - alpha_y)
        )
        self.commands_filtered[2] = (
            self.commands_filtered[2] * alpha_yaw + commands[2] * (1 - alpha_yaw)
        )

        print("commands:", self.commands_filtered)

        # 3. Construct observations
        base_measured_quat = numpy.array([0.0, 0.0, 0.0, 1.0])
        base_measured_angular_velocity = numpy.array([0.0, 0.0, 0.0])

        for i in range(4):
            base_measured_quat[i] = imu_measured_quat[i]
        for i in range(3):
            base_measured_angular_velocity[i] = imu_measured_angular_velocity[i]

        joint_measured_position_for_policy = numpy.zeros(
            self.POLICY_CONTROL_NUM_OF_JOINTS
        )
        joint_measured_velocity_for_policy = numpy.zeros(
            self.POLICY_CONTROL_NUM_OF_JOINTS
        )

        for i in range(self.POLICY_CONTROL_NUM_OF_JOINTS):
            index = self.POLICY_CONTROL_INDEX_OF_JOINTS[i]
            joint_measured_position_for_policy[i] = joint_measured_position[index]
            joint_measured_velocity_for_policy[i] = joint_measured_velocity[index]

        if self.policy_action is None:
            self.policy_action = numpy.zeros(self.POLICY_CONTROL_NUM_OF_JOINTS)

        torch_commands = torch.from_numpy(
            self.commands_filtered
        ).float().unsqueeze(0)
        torch_base_measured_quat = torch.from_numpy(
            base_measured_quat
        ).float().unsqueeze(0)
        torch_base_measured_angular_velocity = torch.from_numpy(
            base_measured_angular_velocity
        ).float().unsqueeze(0)
        torch_joint_measured_position_for_policy = torch.from_numpy(
            joint_measured_position_for_policy
        ).float().unsqueeze(0)
        torch_joint_measured_velocity_for_policy = torch.from_numpy(
            joint_measured_velocity_for_policy
        ).float().unsqueeze(0)
        torch_default_joint_position = torch.from_numpy(
            self.DEFAULT_JOINT_POSITION
        ).float().unsqueeze(0)

        torch_gravity_vector = torch.from_numpy(
            self.GRAVITY_VECTOR
        ).float().unsqueeze(0)
        torch_base_project_gravity = self.torch_quat_rotate_inverse(
            torch_base_measured_quat,
            torch_gravity_vector,
        )
        torch_joint_relative_position_for_policy = (
            torch_joint_measured_position_for_policy
            - torch_default_joint_position
        )
        torch_action = torch.from_numpy(
            self.policy_action
        ).float().unsqueeze(0)
        torch_gait_phase = self.compute_gait_phase()

        obs_buf = torch.cat([
            torch_base_measured_angular_velocity * 0.2,
            torch_base_project_gravity,
            torch_commands,
            torch_joint_relative_position_for_policy,
            torch_joint_measured_velocity_for_policy * 0.05,
            torch_action,
            torch_gait_phase,
        ], dim=-1)

        obs_len = obs_buf.shape[-1]
        stack_size = 20

        if self.obs_buf_stack is None:
            self.obs_buf_stack = torch.cat(
                [obs_buf] * stack_size,
                dim=1,
            ).float()

        self.obs_buf_stack = torch.cat([
            self.obs_buf_stack[:, obs_len:],
            obs_buf,
        ], dim=1).float()

        # 4. Generate action
        action_clip_min = self.ACTION_MIN - numpy.ones_like(self.ACTION_MIN)
        action_clip_max = self.ACTION_MAX + numpy.ones_like(self.ACTION_MAX)

        torch_policy_action = self.policy_model(self.obs_buf_stack).detach()
        torch_policy_action = torch.clip(
            torch_policy_action,
            min=torch.from_numpy(action_clip_min).float().unsqueeze(0),
            max=torch.from_numpy(action_clip_max).float().unsqueeze(0),
        )

        self.policy_action = torch_policy_action.float().numpy().squeeze(0)
        torch_joint_target_position_from_policy = (
            torch_policy_action + torch_default_joint_position
        )
        joint_target_position_from_policy = (
            torch_joint_target_position_from_policy.numpy().squeeze(0)
        )

        joint_target_position = numpy.zeros(self.ROBOT_NUM_OF_JOINTS)
        for i in range(self.POLICY_CONTROL_NUM_OF_JOINTS):
            index = self.POLICY_CONTROL_INDEX_OF_JOINTS[i]
            joint_target_position[index] = joint_target_position_from_policy[i]

        print(joint_target_position)

        # 5. Set position command
        self.client.set_joint_positions({
            "whole_body": joint_target_position,
        })

    def run(self):
        print("Please Press Enter to switch to FSM state 2 (PDstand)")
        input()
        self.client.set_fsm_state(2)

        print("After the robot is standing firmly on the ground, press Enter to switch to FSM state 10 (User command task)")
        input()
        self.client.set_fsm_state(10)
        time.sleep(0.5)

        self.configure_motor_pd()
        self.policy_model = torch.jit.load(
            self.policy_file_path,
            map_location=torch.device("cpu"),
        )

        schedule(self.algorithm, interval=self.CONTROL_PERIOD)

        try:
            run_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()


def main():
    parser = argparse.ArgumentParser(description="GR2 locomotion policy demo")
    parser.add_argument(
        "-p",
        "--path",
        default="policies/policy_jit.pt",
        help="Locomotion policy path",
    )
    args = parser.parse_args()

    policy_file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        args.path,
    )

    demo = GR2WalkDemo(policy_file_path)

    try:
        demo.initialize_joystick()
        demo.run()
    except RuntimeError as error:
        print(error)
        sys.exit(1)


if __name__ == "__main__":
    main()

