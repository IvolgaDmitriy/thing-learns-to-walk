"""Python gravity-vector display, sharing the causal EKF with MCAP replay."""

import argparse
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np

from .imu_calibration import read_bag
from .imu_ekf import CalibratedEkf, check_recording, load_bundle, vector


@contextmanager
def sdk_messages(serial, timeout_s, stop):
    """Subscribe to native Wuji IMU only; never configure or command joints."""
    from wuji_sdk import SdkManager, WujiHand2

    samples = queue.Queue(maxsize=1000)
    errors = queue.SimpleQueue()
    manager = SdkManager.instance()
    subscription = None

    def receive(frame):
        a, w = frame.linear_acceleration, frame.angular_velocity
        sample = {
            "timestamp_ns": int(frame.header.timestamp_us) * 1000,
            "frame_id": "wuji_sdk_native",
            "source": "wuji_sdk",
            "accel": [a.x, a.y, a.z],
            "gyro": [w.x, w.y, w.z],
            "received": time.monotonic(),
        }
        try:
            samples.put_nowait(sample)
        except queue.Full:
            errors.put("IMU processing fell behind; refusing to silently discard sensor samples")

    def messages():
        last = time.monotonic()
        while not stop.is_set():
            if not errors.empty():
                raise ConnectionError(str(errors.get()))
            try:
                sample = samples.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() - last > timeout_s:
                    raise TimeoutError("No fresh IMU messages from Wuji SDK") from None
                continue
            last = time.monotonic()
            if last - sample["received"] > timeout_s:
                raise TimeoutError("Wuji IMU queue is stale")
            yield sample

    try:
        hand = manager.connect(sn=serial, device_name="gravity-view")
        if not isinstance(hand, WujiHand2) or hand.serial_number != serial:
            raise ValueError("Expected the specified Wuji Hand 2")
        if hand.handedness().get() != "left":
            raise ValueError("This calibration/viewer is for the physical left hand")
        subscription = hand.imu().subscribe_with_callback(receive, on_error=errors.put)
        yield messages()
    finally:
        try:
            if subscription is not None:
                subscription.close()
        finally:
            manager.disconnect_all()


def bag_messages(recording):
    for index, timestamp in enumerate(recording.time):
        yield {
            "timestamp_ns": round(timestamp * 1e9) + 1,
            "frame_id": recording.metadata["frame_id"],
            "accel": recording.accel[index],
            "gyro": recording.gyro[index],
        }


def estimate_messages(messages, bundle, stop, speed=None, max_samples=None):
    estimator = CalibratedEkf(bundle)
    origin = None
    wall_start = time.monotonic()
    periods = deque(maxlen=100)
    previous = None
    for count, message in enumerate(messages):
        if stop.is_set():
            break
        expected = bundle.get("sensor_convention") if message.get("source") == "wuji_sdk" else bundle["sensor_frame_id"]
        if message["frame_id"] != expected:
            raise ValueError("Live IMU frame_id differs from the tuned recording")
        stamp = message["timestamp_ns"]
        if not isinstance(stamp, int) or stamp <= 0:
            raise ValueError("IMU header timestamp must be a positive integer in nanoseconds")
        if origin is None:
            origin = stamp
        elapsed = (stamp - origin) * 1e-9
        if previous is not None:
            periods.append((stamp - previous) * 1e-9)
        previous = stamp
        if len(periods) == periods.maxlen:
            rate = 1 / np.median(periods)
            if not 0.8 <= rate / bundle["sample_rate_hz"] <= 1.2:
                raise ValueError("Live IMU rate differs from tuned rate by more than 20%")
        if speed and stop.wait(max(0, wall_start + elapsed / speed - time.monotonic())):
            break
        gravity, accel, gyro = estimator.update(elapsed, message["accel"], message["gyro"])
        if gravity is not None:
            yield {
                "time": elapsed,
                "gravity": gravity.copy(),
                "accel": accel,
                "gyro": gyro,
                "tilt_std_deg": estimator.ekf.tilt_std_deg,
                "accepted": estimator.ekf.accepted,
                "received": message.get("received", time.monotonic()),
            }
        if max_samples is not None and count + 1 >= max_samples:
            break


class GravityPlot:
    def __init__(self, plt):
        self.plt = plt
        self.figure = plt.figure(figsize=(11, 5.5), layout="constrained")
        self.space = self.figure.add_subplot(121, projection="3d")
        self.trace = self.figure.add_subplot(122)
        self.space.set(
            xlim=(-1.15, 1.15),
            ylim=(-1.15, 1.15),
            zlim=(-1.15, 1.15),
            xlabel="Palm X (thumb)",
            ylabel="Palm Y (back)",
            zlabel="Palm Z (wrist)",
            title="Gravity in native left-palm coordinates",
        )
        self.space.set_box_aspect((1, 1, 1))
        self.space.view_init(elev=23, azim=-55)
        for axis, color in zip(np.eye(3), ("#b74d4d", "#488953", "#4976a8"), strict=True):
            self.space.plot([0, axis[0]], [0, axis[1]], [0, axis[2]], color=color, alpha=0.35)
        self.trace.set(xlabel="Sensor time (s)", ylabel="Unit gravity component", ylim=(-1.1, 1.1))
        self.lines = [
            self.trace.plot([], [], label=axis, color=color)[0]
            for axis, color in zip("xyz", ("#b74d4d", "#488953", "#4976a8"), strict=True)
        ]
        self.trace.legend(loc="lower right")
        self.trace.grid(alpha=0.2)
        (self.filtered,) = self.space.plot([], [], [], color="#265cc4", linewidth=3, marker="o", label="EKF gravity")
        (self.apparent,) = self.space.plot(
            [], [], [], color="#e0993b", linewidth=1.5, linestyle="--", label="Apparent gravity from accel"
        )
        self.space.legend(loc="upper left", fontsize=8)
        self.title = self.figure.suptitle("Waiting for stationary IMU initialization…")
        self.history = deque(maxlen=3000)

    def update(self, estimates):
        self.history.extend(estimates)
        if not self.history:
            return
        latest = self.history[-1]
        gravity = latest["gravity"]
        apparent = -vector(latest["accel"])
        norm = np.linalg.norm(apparent)
        apparent = apparent / norm if norm > 1e-12 else np.zeros(3)
        self.filtered.set_data_3d([0, gravity[0]], [0, gravity[1]], [0, gravity[2]])
        self.apparent.set_data_3d([0, apparent[0]], [0, apparent[1]], [0, apparent[2]])
        while len(self.history) > 1 and self.history[0]["time"] < latest["time"] - 15:
            self.history.popleft()
        times = [row["time"] for row in self.history]
        values = np.array([row["gravity"] for row in self.history])
        for index, line in enumerate(self.lines):
            line.set_data(times, values[:, index])
        self.trace.set_xlim(max(0, latest["time"] - 15), max(15, latest["time"]))
        correction = "accepted" if latest["accepted"] else "rejected"
        self.title.set_text(
            f"g = [{gravity[0]:+.3f}, {gravity[1]:+.3f}, {gravity[2]:+.3f}]  |  "
            f"model tilt σ = {latest['tilt_std_deg']:.2f}°  |  accel correction {correction}"
        )
        self.figure.canvas.draw_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serial", help="read the physical left hand's IMU directly through wuji-sdk")
    source.add_argument("--bag", type=Path, help="replay MCAP instead of connecting to hardware")
    parser.add_argument("--topic", help="IMU topic inside --bag")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--speed", type=float, default=1.0, help="bag playback speed")
    parser.add_argument("--backend", default="WebAgg", help="Matplotlib backend (default browser viewer)")
    parser.add_argument("--headless", action="store_true", help="process a finite bag and save a figure")
    parser.add_argument("--output", type=Path, help="new final PNG/SVG file")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    if (args.headless and (args.bag is None or args.output is None)) or args.speed <= 0 or args.timeout <= 0:
        parser.error("Headless mode needs --bag and --output; speed/timeout must be positive")
    if bool(args.bag) != bool(args.topic):
        parser.error("--topic is required with --bag and is not used in SDK live mode")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    stop = threading.Event()
    try:
        import matplotlib

        matplotlib.use("Agg" if args.headless else args.backend)
        matplotlib.rcParams.update(
            {"webagg.address": "127.0.0.1", "webagg.port": 8989, "webagg.open_in_browser": False}
        )
        import matplotlib.pyplot as plt

        bundle = load_bundle(args.config)
        if args.serial:
            if bundle.get("sensor_convention") != "wuji_sdk_native":
                raise ValueError("Live SDK requires tuning data declared as unmodified wuji_sdk_native IMU axes/units")
            if bundle.get("device_serial") not in (None, args.serial):
                raise ValueError("Physical serial number differs from the tuned sensor")
        recording = read_bag(args.bag, args.topic) if args.bag else None
        if recording is not None:
            check_recording(recording, bundle)
        plot = GravityPlot(plt)
        if args.headless:
            estimates = list(estimate_messages(bag_messages(recording), bundle, stop, max_samples=args.max_samples))
            if not estimates:
                raise ValueError("EKF did not initialize; begin the bag while stationary")
            plot.update(estimates[-3000:])
        else:
            pending = queue.Queue(maxsize=3000)
            state = {"done": False, "error": None}

            def consume(messages):
                for estimate in estimate_messages(
                    messages,
                    bundle,
                    stop,
                    speed=args.speed if recording is not None else None,
                    max_samples=args.max_samples,
                ):
                    # Only display snapshots may be discarded, never EKF input.
                    with suppress(queue.Full):
                        pending.put_nowait(estimate)

            def worker():
                try:
                    if recording is not None:
                        consume(bag_messages(recording))
                    else:
                        with sdk_messages(args.serial, args.timeout, stop) as messages:
                            consume(messages)
                except Exception as error:
                    state["error"] = str(error)
                finally:
                    state["done"] = True

            thread = threading.Thread(target=worker, name="imu-ekf", daemon=True)
            thread.start()

            def refresh():
                estimates = []
                while True:
                    try:
                        estimates.append(pending.get_nowait())
                    except queue.Empty:
                        break
                plot.update(estimates)
                if state["error"]:
                    plot.title.set_text(f"IMU stopped: {state['error']}")
                    plot.figure.canvas.draw_idle()
                elif state["done"]:
                    plot.title.set_text("Replay complete — Ctrl-C to exit the browser server")
                    plot.figure.canvas.draw_idle()
                elif recording is None and plot.history and time.monotonic() - plot.history[-1]["received"] > 0.5:
                    plot.title.set_text("IMU data is stale")
                    plot.figure.canvas.draw_idle()

            timer = plot.figure.canvas.new_timer(interval=50)
            timer.add_callback(refresh)
            timer.start()
            print("Gravity viewer: http://127.0.0.1:8989 (WebAgg) or the selected desktop backend", flush=True)
            try:
                plt.show()
            finally:
                stop.set()
                timer.stop()
                thread.join(timeout=5)
            if state["error"]:
                raise ValueError(state["error"])
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            plot.figure.savefig(args.output, dpi=150)
            print(f"Saved {args.output}")
        plt.close(plot.figure)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, KeyError, TypeError, ImportError) as error:
        parser.exit(2, f"walk-imu-view: {error}\n")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
