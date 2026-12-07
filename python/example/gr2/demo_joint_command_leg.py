from tracemalloc import start

from fourier_aurora_client import AuroraClient
import time

# Initialize client
client = AuroraClient.get_instance(domain_id=123, robot_name='gr2')

print("Initializing robot for joint control...")



group_names = {
    'left_leg': ["hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll"],
    'right_leg': ["hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll"]
}

# Step 1: Set FSM state to User Command State
cmd = input("Press Enter to set FSM to User Command State (state 10)...")
client.set_fsm_state(10)
time.sleep(0.5)

# Step 2: Configure motor gains
cmd = input("Press Enter to configure motor PD gains...")
print("Configuring motor PD gains...")
kp_config = {
    "left_leg": [180, 180, 120, 180, 40, 20],
    "right_leg": [180, 180, 120, 180, 40, 20],
}

kd_config = {
    "left_leg": [21, 10, 8, 21, 5, 2],
    "right_leg": [21, 10, 8, 21, 5, 2],
}

client.set_motor_cfg_pd(kp_config=kp_config, kd_config=kd_config)
time.sleep(1.0)

# Read back the configuration
print("LEFT LEG CONFIGURATION")
actual_kp = client.get_group_motor_cfg('left_leg', 'pd_kp')
actual_kd = client.get_group_motor_cfg('left_leg', 'pd_kd')
print(f"Configured Kp: {kp_config['left_leg']}")
print(f"Actual Kp: {actual_kp}")
print(f"Configured Kd: {kd_config['left_leg']}")
print(f"Actual Kd: {actual_kd}")


print("\nRIGHT LEG CONFIGURATION")
actual_kp = client.get_group_motor_cfg('right_leg', 'pd_kp')
actual_kd = client.get_group_motor_cfg('right_leg', 'pd_kd')   
print(f"Configured Kp: {kp_config['right_leg']}")
print(f"Actual Kp: {actual_kp}")
print(f"Configured Kd: {kd_config['right_leg']}")
print(f"Actual Kd: {actual_kd}") 




# Step 4: Go to zero position with interpolation
cmd = input("Press Enter to go to zero position...")
print("\nGoing to zero position...")
target_pos = {
    'left_leg': [0.0] * 6,
    'right_leg': [0.0] * 6,
}

# Get current position (should be at target)
start_pos = {
    'left_leg': client.get_group_state('left_leg', key='position'),
    'right_leg': client.get_group_state('right_leg', key='position'),
}


print("\nMoving to target position...")
total_steps = 200
dt = 0.01

for step in range(total_steps + 1):
    pos_cmd = {}
    for group_name in target_pos.keys():
        # Linear interpolation from current to target
        group_pos_cmd = [
            start + (target - start) * step / total_steps 
            for start, target in zip(start_pos[group_name], target_pos[group_name])
        ]
        pos_cmd[group_name] = group_pos_cmd
    
    client.set_group_cmd(position_cmd=pos_cmd)
    time.sleep(dt)

print("Zero-Target position reached")
time.sleep(0.5)

# Step 4: Get current positions
cmd = input("Press Enter to  move to target joint positions...")
print("Reading current positions...")
current_pos = {
    'left_leg': client.get_group_state('left_leg', key='position'),
    'right_leg': client.get_group_state('right_leg', key='position'),
}
print(f"  Left leg: {[f'{p:.3f}' for p in current_pos['left_leg']]}")
print(f"  Right leg: {[f'{p:.3f}' for p in current_pos['right_leg']]}")
target_pos = {
    'left_leg': [-0.1309, 0.0, 0.2618, 0.2618, -0.1309, 0.0],
    'right_leg': [-0.1309, 0.0, 0.2618, 0.2618, -0.1309, 0.0],
}

print("\nMoving to target positions one joint at a time...")
total_steps = 200
dt = 0.01
hold_steps = 100
hold_dt = 0.01

for group_name in target_pos.keys():
    for idx, joint_name in enumerate(group_names[group_name]):
        cmd = input(
            f"Press Enter to move {group_name} joint '{joint_name}' "
            f"to target {target_pos[group_name][idx]:.3f} rad "
            "and leave it there (s to skip)..."
        )
        if cmd.strip().lower() == 's':
            continue

        print(f"Moving {group_name} joint '{joint_name}' to target position {target_pos[group_name][idx]:.3f}...")
        _start = current_pos[group_name][idx]
        _target = target_pos[group_name][idx]
        group_pos_cmd = current_pos[group_name].copy()

        # Reach the requested target once with linear interpolation.
        for step in range(total_steps + 1):
            cmd_value = _start + (_target - _start) * step / total_steps
            group_pos_cmd[idx] = cmd_value
            client.set_group_cmd(position_cmd={group_name: group_pos_cmd.copy()})
            time.sleep(dt)

        # Keep the selected joint and all previous joint targets at their
        # final commanded positions. Do not interpolate back to the start.
        current_pos[group_name][idx] = _target
        print(f"Target reached and held: {group_name} '{joint_name}' = {_target:.3f} rad")
        for _ in range(hold_steps):
            client.set_group_cmd(position_cmd={
                group_name: current_pos[group_name].copy()
            })
            time.sleep(hold_dt)


print("\nAll requested target positions reached")
print("Left leg:", [f'{p:.3f}' for p in client.get_group_state('left_leg', 'position')])
print("Right leg:", [f'{p:.3f}' for p in client.get_group_state('right_leg', 'position')])
print("Holding final positions. Press Ctrl+C to stop...")

try:
    while True:
        client.set_group_cmd(position_cmd={
            'left_leg': current_pos['left_leg'].copy(),
            'right_leg': current_pos['right_leg'].copy(),
        })
        time.sleep(hold_dt)
except KeyboardInterrupt:
    print("\nJoint control test stopped. Commands are no longer being sent.")
finally:
    client.close()