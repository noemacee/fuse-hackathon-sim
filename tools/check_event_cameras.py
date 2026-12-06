"""Save a single wrist or overhead RGB frame during event bring-up."""

import argparse
from pathlib import Path


def zed_api():
    try:
        import pyzed.sl as sl
    except ImportError as exc:
        raise SystemExit(f"Use the event's ZED SDK Python interpreter: {exc}") from exc
    return sl


def capture_wrist(serial, output):
    sl = zed_api()
    params = sl.InitParameters()
    params.set_from_serial_number(serial)
    params.depth_mode = sl.DEPTH_MODE.NONE
    camera = sl.Camera()
    status = camera.open(params)
    if status != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"Could not open ZED serial {serial}: {status}")
    try:
        for _ in range(20):
            status = camera.grab()
            if status == sl.ERROR_CODE.SUCCESS:
                break
        else:
            raise SystemExit(f"Could not grab a ZED RGB frame: {status}")
        image = sl.Mat()
        status = camera.retrieve_image(image, sl.VIEW.LEFT)
        if status != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"Could not retrieve the rectified left ZED image: {status}")
        output.parent.mkdir(parents=True, exist_ok=True)
        status = image.write(str(output))
        if status != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"Could not save {output}: {status}")
        info = camera.get_camera_information()
        left = info.camera_configuration.calibration_parameters.left_cam
        print(f"ZED {info.serial_number} · rectified left RGB · depth off")
        print(f"{image.get_width()}x{image.get_height()} · "
              f"fx={left.fx:.2f} fy={left.fy:.2f} cx={left.cx:.2f} cy={left.cy:.2f}")
        print(output)
    finally:
        camera.close()


def capture_overhead(device, output):
    import cv2

    from yam_starter.core import Failed
    from yam_starter.rgb_station import open_cv_reader

    try:
        read_rgb, release = open_cv_reader(device)
        try:
            rgb = read_rgb()
        finally:
            release()
    except Failed as exc:
        raise SystemExit(str(exc)) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise SystemExit(f"Could not save {output}")
    print(f"Overhead {device} · {rgb.shape[1]}x{rgb.shape[0]} RGB")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("zed-list", help="List ZED models and serial numbers")
    wrist = commands.add_parser("wrist", help="Save the rectified left ZED image with depth off")
    wrist.add_argument("serial", type=int)
    wrist.add_argument("--output", type=Path, default=Path("outputs/bringup/wrist.png"))
    overhead = commands.add_parser("overhead", help="Save RGB from an overhead camera device")
    overhead.add_argument("device")
    overhead.add_argument("--output", type=Path, default=Path("outputs/bringup/top.png"))
    args = parser.parse_args()
    if args.command == "zed-list":
        devices = zed_api().Camera.get_device_list()
        if not devices:
            raise SystemExit("No ZED cameras found by the SDK.")
        for device in devices:
            print(f"{device.camera_model} · serial {device.serial_number}")
    elif args.command == "wrist":
        capture_wrist(args.serial, args.output)
    else:
        capture_overhead(args.device, args.output)


if __name__ == "__main__":
    main()
