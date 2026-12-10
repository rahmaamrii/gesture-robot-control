#!/usr/bin/env python3
"""Gesture -> Kinova Gen3 joint motion (Kortex API), with return to the camera ("watch") pose.

Listens to /gesture_cmd (std_msgs/String, sent by rt_gesture.py --send ...).
For each command: move 2 joints by small angles relative to the watch pose, hold, then come back to the
watch pose, so the wrist camera looks at the user again. While moving it publishes /robot_busy = True
(rt_gesture.py pauses recognition then).

The watch pose = the joint angles of the arm when this script starts. Put the arm in your camera pose first.
SAFETY: small angles, slow moves (--move-time), keep the area clear, emergency stop within reach.
Ctrl+C stops the arm. Use --dry-run first: it connects and prints, but never moves.
"""
import argparse, getpass, sys, threading, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool
from kortex_api.TCPTransport import TCPTransport
from kortex_api.RouterClient import RouterClient, RouterClientSendOptions
from kortex_api.SessionManager import SessionManager
from kortex_api.autogen.messages import Session_pb2, Base_pb2
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient

# gesture -> {joint number (1..7): degrees relative to the watch pose}. Edit here if you want other moves.
ACTIONS = {
    "G17": {1: +10, 6: +10},    # base turns one way + wrist bends
    "G18": {1: -10, 6: -10},    # opposite of G17
    "G37": {1: +10, 7: +30},    # base turns + wrist rotates
    "G46": {1: -10, 7: -30},    # opposite of G37
    "G11": {5: +15, 7: +30},    # forearm rotates + wrist rotates
    "G45": {5: -15, 7: -30},    # opposite of G11
}
LIMITED = {2: 128.0, 4: 147.0, 6: 120.0}    # Gen3 7-DoF joints with limits (deg, +/-); others turn freely
MARGIN = 5.0


def signed(a):
    return (a + 180.0) % 360.0 - 180.0


class Exec(Node):
    def __init__(self, a, base):
        super().__init__("robot_gesture_exec")
        self.a, self.base = a, base
        self.busy, self.failed = False, False
        self.pub = self.create_publisher(Bool, "/robot_busy", 10)
        self.create_subscription(String, a.topic, self.on_cmd, 10)
        if base is not None and not a.dry_run:
            mode = Base_pb2.ServoingModeInformation()
            mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
            base.SetServoingMode(mode)
        if base is not None:
            self.watch = [j.value for j in base.GetMeasuredJointAngles().joint_angles]
        else:
            self.watch = [0.0] * 7
        print("watch pose (deg):", [round(signed(v), 1) for v in self.watch])
        for g, mv in ACTIONS.items():
            ok, msg = self.check(mv)
            print(f"  {g}: " + ", ".join(f"joint {j} {d * a.scale:+.0f} deg" for j, d in mv.items()) + ("" if ok else f"  -> BLOCKED: {msg}"))
        print(f"listening on {a.topic} ({'DRY RUN: the arm will NOT move' if a.dry_run else 'LIVE: the arm WILL move'})", flush=True)
        self.publish_busy(False)

    def check(self, mv):
        for j, d in mv.items():
            if j in LIMITED and abs(signed(self.watch[j - 1]) + d * self.a.scale) > LIMITED[j] - MARGIN:
                return False, f"joint {j} would pass its limit"
        return True, ""

    def publish_busy(self, b):
        self.pub.publish(Bool(data=b))

    def on_cmd(self, msg):
        g = msg.data.strip()
        if g not in ACTIONS:
            print(f"[{time.strftime('%H:%M:%S')}] {g}: no action defined, ignored", flush=True); return
        if self.busy or self.failed:
            print(f"[{time.strftime('%H:%M:%S')}] {g}: ignored ({'busy' if self.busy else 'stopped after an error, restart the script'})", flush=True); return
        ok, why = self.check(ACTIONS[g])
        if not ok:
            print(f"[{time.strftime('%H:%M:%S')}] {g}: BLOCKED, {why}", flush=True); return
        self.busy = True
        self.publish_busy(True)
        threading.Thread(target=self.run, args=(g,), daemon=True).start()

    def move_speed(self, angles):
        """Joint-speed mode: turn only the joints that must change, at constant speed, then stop."""
        now = [j.value for j in self.base.GetMeasuredJointAngles().joint_angles]
        d = [signed(t - n) for t, n in zip(angles, now)]
        sp = [x / self.a.move_time if abs(x) > 0.3 else 0.0 for x in d]
        if max(abs(v) for v in sp) > 20.0:
            print("  !! speed above 20 deg/s refused", flush=True); return False
        print("  joint speeds (deg/s):", [round(v, 1) for v in sp], flush=True)
        js = Base_pb2.JointSpeeds()
        for i, v in enumerate(sp):
            q = js.joint_speeds.add()
            q.joint_identifier, q.value, q.duration = i, v, 0
        try:
            self.base.SendJointSpeedsCommand(js)
            time.sleep(self.a.move_time)
        finally:
            self.base.Stop()
        time.sleep(0.3)
        now = [j.value for j in self.base.GetMeasuredJointAngles().joint_angles]
        err = max(abs(signed(t - n)) for t, n in zip(angles, now))
        print("  joints now (deg):", [round(signed(v), 1) for v in now], f"| max error {err:.1f} deg", flush=True)
        return err < 3.0

    def move(self, angles):
        """Reach these 7 joint angles in --move-time seconds; True if it ended normally."""
        if self.base is None or self.a.dry_run:
            time.sleep(self.a.move_time); return True
        if self.a.speed_mode:
            return self.move_speed(angles)
        act = Base_pb2.Action()
        act.name, act.application_data = "gesture move", ""
        for i, v in enumerate(angles):
            ja = act.reach_joint_angles.joint_angles.joint_angles.add()
            ja.joint_identifier, ja.value = i, v % 360.0
        if not self.a.no_constraint:
            act.reach_joint_angles.constraint.type = Base_pb2.JOINT_CONSTRAINT_DURATION
            act.reach_joint_angles.constraint.value = self.a.move_time
        print("  target (robot angles 0-360):", [round(v % 360.0, 1) for v in angles], flush=True)
        done, ev = threading.Event(), {}

        def cb(n):
            if n.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
                ev["e"] = n.action_event
                if n.action_event == Base_pb2.ACTION_ABORT:
                    try:
                        why = Base_pb2.SubErrorCodes.Name(n.abort_details)
                    except Exception:
                        why = str(n.abort_details)
                    info = [(t.trajectory_info_type, t.joint_index) for t in n.trajectory_info]
                    print(f"  !! ABORT reason: {why} ({n.abort_details}) | trajectory info (type, joint index): {info}", flush=True)
                done.set()
        h = self.base.OnNotificationActionTopic(cb, Base_pb2.NotificationOptions())
        try:
            self.base.ExecuteAction(act)
            finished = done.wait(self.a.move_time + 10.0)
        finally:
            self.base.Unsubscribe(h)
        if not finished:
            print(f"  !! no END/ABORT message within {self.a.move_time + 10.0:.0f} s", flush=True)
        now = [round(signed(j.value), 1) for j in self.base.GetMeasuredJointAngles().joint_angles]
        print("  joints now (deg):", now, flush=True)
        return finished and ev.get("e") == Base_pb2.ACTION_END

    def run(self, g):
        t0 = time.time()
        target = list(self.watch)
        for j, d in ACTIONS[g].items():
            target[j - 1] = self.watch[j - 1] + d * self.a.scale
        print(f"[{time.strftime('%H:%M:%S')}] {g}: " + ", ".join(f"joint {j} {d * self.a.scale:+.0f}" for j, d in ACTIONS[g].items())
              + (" (dry run)" if self.a.dry_run else ""), flush=True)
        try:
            ok = self.move(target)
            if ok:
                time.sleep(self.a.hold)
                ok = self.move(self.watch)
            if not ok:
                self.failed = True
                print("  !! movement aborted or timed out: no more commands. Check the arm, then restart this script.", flush=True)
            else:
                print(f"  done, back at watch pose ({time.time() - t0:.1f} s)", flush=True)
        except Exception as e:
            self.failed = True
            print("  !! Kortex error:", e, "-- no more commands. Restart this script.", flush=True)
        time.sleep(self.a.settle)
        self.busy = False
        self.publish_busy(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.2.123")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--topic", default="/gesture_cmd")
    ap.add_argument("--dry-run", action="store_true", help="connect, read the pose and print, but never move the arm")
    ap.add_argument("--no-robot", action="store_true", help="do not connect at all (test the ROS side only)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all angles (0.5 = half as big)")
    ap.add_argument("--move-time", type=float, default=2.0, help="s for each move (out, and back)")
    ap.add_argument("--speed-mode", action="store_true", help="move with joint speeds instead of a planned trajectory")
    ap.add_argument("--no-constraint", action="store_true", help="let the robot choose the move speed (no duration constraint)")
    ap.add_argument("--hold", type=float, default=0.5, help="s at the moved pose before coming back")
    ap.add_argument("--settle", type=float, default=0.5, help="s after the return before /robot_busy goes False")
    a, ros_args = ap.parse_known_args()
    if a.scale > 1.5:
        sys.exit("--scale above 1.5 refused (safety)")
    if a.move_time < 1.0:
        sys.exit("--move-time below 1 s refused (safety)")

    t = r = sm = base = None
    if not a.no_robot:
        pw = getpass.getpass(f"Kortex password for {a.user} (input hidden): ")
        t = TCPTransport()
        r = RouterClient(t, RouterClient.basicErrorCallback)
        t.connect(a.ip, 10000)
        sm = SessionManager(r)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = a.user, pw
        info.session_inactivity_timeout = 60000
        info.connection_inactivity_timeout = 2000
        sm.CreateSession(info)
        base = BaseClient(r)
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = Exec(a, base)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if base is not None:
            try:
                if not a.dry_run:
                    base.Stop()
                    print("arm stopped")
            except Exception as e:
                print("stop failed:", e)
            opts = RouterClientSendOptions()
            opts.timeout_ms = 1000
            sm.CloseSession(opts)
            t.disconnect()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
