#!/usr/bin/env python3
"""READ-ONLY: reads the Vision module's own intrinsics with the Kortex API
and writes two ROS calibration files. It changes nothing on the arm."""
import getpass, os, sys
from kortex_api.TCPTransport import TCPTransport
from kortex_api.RouterClient import RouterClient, RouterClientSendOptions
from kortex_api.SessionManager import SessionManager
from kortex_api.autogen.messages import Session_pb2, DeviceConfig_pb2, VisionConfig_pb2 as VC
from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient
from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder

IP, PORT = "192.168.2.123", 10000
OUT = os.path.join(ROOT, "calib")


def show(tag, p):
    d = p.distortion_coeffs
    print(f"{tag}: fx={p.focal_length_x:.3f} fy={p.focal_length_y:.3f} "
          f"cx={p.principal_point_x:.3f} cy={p.principal_point_y:.3f} "
          f"dist=[{d.k1:.5f} {d.k2:.5f} {d.p1:.5f} {d.p2:.5f} {d.k3:.5f}] (resolution enum {p.resolution})")


def write_ini(path, name, w, h, p):
    fx, fy = p.focal_length_x, p.focal_length_y
    cx, cy = p.principal_point_x, p.principal_point_y
    d = p.distortion_coeffs
    with open(path, "w") as f:
        f.write(f"""# Camera intrinsics read from the Vision module (Kortex API)

[image]

width
{w}

height
{h}

[{name}]

camera matrix
{fx:.6f} 0.00000 {cx:.6f}
0.00000 {fy:.6f} {cy:.6f}
0.00000 0.00000 1.00000

distortion
{d.k1:.6f} {d.k2:.6f} {d.p1:.6f} {d.p2:.6f} {d.k3:.6f}


rectification
1.00000 0.00000 0.00000
0.00000 1.00000 0.00000
0.00000 0.00000 1.00000

projection
{fx:.6f} 0.00000 {cx:.6f} 0.00000
0.00000 {fy:.6f} {cy:.6f} 0.00000
0.00000 0.00000 1.00000 0.00000
""")
    print("  wrote", path)


def main():
    pw = getpass.getpass("Kortex password for admin (input hidden): ")
    t = TCPTransport()
    r = RouterClient(t, RouterClient.basicErrorCallback)
    t.connect(IP, PORT)
    sm = SessionManager(r)
    info = Session_pb2.CreateSessionInfo()
    info.username, info.password = "admin", pw
    info.session_inactivity_timeout = 10000
    info.connection_inactivity_timeout = 2000
    sm.CreateSession(info)
    try:
        dm, vc = DeviceManagerClient(r), VisionConfigClient(r)
        ids = [h.device_identifier for h in dm.ReadAllDevices().device_handle
               if h.device_type == DeviceConfig_pb2.VISION]
        if len(ids) != 1:
            sys.exit(f"Expected 1 vision device, found {len(ids)}")
        vid = ids[0]
        print("Vision device id:", vid)
        os.makedirs(OUT, exist_ok=True)

        # Intrinsics of the resolution each sensor is streaming now
        for sensor, tag in [(VC.SENSOR_COLOR, "ACTIVE color"), (VC.SENSOR_DEPTH, "ACTIVE depth")]:
            sid = VC.SensorIdentifier()
            sid.sensor = sensor
            show(tag, vc.GetIntrinsicParameters(sid, vid))

        # Intrinsics for the exact resolutions ROS uses -> .ini files
        for sensor, res, name, w, h in [(VC.SENSOR_COLOR, VC.RESOLUTION_1280x720, "color", 1280, 720),
                                        (VC.SENSOR_DEPTH, VC.RESOLUTION_480x270, "depth", 480, 270)]:
            pid = VC.IntrinsicProfileIdentifier()
            pid.sensor, pid.resolution = sensor, res
            p = vc.GetIntrinsicParametersProfile(pid, vid)
            show(f"{name} {w}x{h}", p)
            write_ini(os.path.join(OUT, f"{name}_{w}x{h}.ini"), name, w, h, p)
    finally:
        opts = RouterClientSendOptions()
        opts.timeout_ms = 1000
        sm.CloseSession(opts)
        t.disconnect()


if __name__ == "__main__":
    main()
