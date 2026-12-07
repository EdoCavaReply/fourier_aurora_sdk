"""Diagnostica di SOLA LETTURA per Aurora: non invia nessun comando al robot.

Uso: python3 aurora_diag.py [secondi]
Lanciarlo una volta a robot fermo e una volta mentre gira il vostro controller.
"""
import sys
import time

import numpy as np
import fourier_msgs.msg.MotionControlCmd as MotionControlCmd
from fourier_aurora_client import AuroraClient
from fourier_aurora_client.qos_profile import SubscriberQosProfile

DURATA = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
GRUPPI = ["left_leg", "right_leg", "waist"]

client = AuroraClient.get_instance(domain_id=123, robot_name="gr2")
if client is None:
    sys.exit("Connessione fallita: AuroraCore attivo? domain id / FOURIERDDS_ROS_COMPATIBLE corretti?")

# Ascolta i comandi che arrivano sul bus (da qualunque processo)
comandi = []  # (istante, nomi dei gruppi)


def su_comando(msg):
    comandi.append((time.monotonic(), tuple(g.group_name() for g in msg.group_cmd())))


sub = client._dds_interface.create_subscription(
    MotionControlCmd.RobotControlGroupCmdPubSubType, "robot_control_group_cmd",
    su_comando, SubscriberQosProfile.best_effort())
time.sleep(1.0)

print("FSM:", client.get_fsm_state(), client.get_fsm_name())
for g in GRUPPI:
    for k in ("pd_kp", "pd_kd"):
        print(f"{g:10s} {k}: {np.round(client.get_group_motor_cfg(g, k), 2)}")
print("quat_xyzw:", np.round(client.get_base_data("quat_xyzw"), 3))
print("omega_B  :", np.round(client.get_base_data("omega_B"), 3))
for g in GRUPPI:
    print(f"q {g:10s}: {np.round(client.get_group_state(g, 'position'), 3)}")

# Ogni messaggio ricevuto crea una lista nuova: conto i cambi di oggetto
sorgenti = {
    "IMU": lambda: client.get_base_data("quat_xyzw"),
    "giunti": lambda: client.get_group_state("left_leg", "position"),
}
ultimo = {n: f() for n, f in sorgenti.items()}
arrivi = {n: [] for n in sorgenti}
comandi.clear()
fine = time.monotonic() + DURATA
while time.monotonic() < fine:
    for n, f in sorgenti.items():
        v = f()
        if v is not ultimo[n]:
            ultimo[n] = v
            arrivi[n].append(time.monotonic())
    time.sleep(0.0005)


def stampa(nome, t):
    if len(t) < 2:
        print(f"{nome:8s}: {len(t)} messaggi")
        return
    d = np.diff(t) * 1000
    print(f"{nome:8s}: {1000 / d.mean():6.1f} Hz | intervallo mediano {np.median(d):.1f} ms, "
          f"p99 {np.percentile(d, 99):.1f} ms, max {d.max():.1f} ms")


print()
for n, t in arrivi.items():
    stampa(n, t)
stampa("comandi", [c[0] for c in comandi])
print("gruppi comandati:", sorted({c[1] for c in comandi}))
client.close()
