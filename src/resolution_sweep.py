import cv2
import torch
import time
import threading
from ultralytics import YOLO

VIDEO = "datasets/videos/test.mp4"
NUM_CAMERAS = 4
TARGET_FPS = 17.14
RUN_SECONDS = 30
RESOLUTIONS = [640, 512, 416]

class Camera:
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.lock = threading.Lock()
        self.latest = None
        self.produced = 0
        self.overwritten = 0
        self.running = True
        self.thread = threading.Thread(target=self.reader, daemon=True)

    def start(self):
        self.thread.start()

    def reader(self):
        cap = cv2.VideoCapture(VIDEO)
        if not cap.isOpened():
            self.running = False
            return

        interval = 1.0 / TARGET_FPS
        next_time = time.perf_counter()

        while self.running:
            remaining = next_time - time.perf_counter()
            if remaining > 0:
                time.sleep(min(remaining, 0.005))
                continue

            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            with self.lock:
                if self.latest is not None:
                    self.overwritten += 1

                self.produced += 1
                self.latest = (self.produced, frame, time.perf_counter())

            next_time += interval
            if time.perf_counter() - next_time > interval:
                next_time = time.perf_counter() + interval

        cap.release()

    def take(self):
        with self.lock:
            item = self.latest
            self.latest = None
            return item

    def reset(self):
        with self.lock:
            self.produced = 0
            self.overwritten = 0
            self.latest = None

    def stop(self):
        self.running = False
        self.thread.join(timeout=3)

print("Loading YOLO11 Nano...")
model = YOLO("yolo11n.pt")

cameras = [Camera(i + 1) for i in range(NUM_CAMERAS)]
for camera in cameras:
    camera.start()

time.sleep(1)

# Warm-up
for size in RESOLUTIONS:
    sample = []
    for camera in cameras:
        item = camera.take()
        if item is not None:
            sample.append(item[1])

    if sample:
        model.predict(sample, device=0, imgsz=size, verbose=False)
        torch.cuda.synchronize()

results_summary = []

for size in RESOLUTIONS:
    for camera in cameras:
        camera.reset()

    processed = [0] * NUM_CAMERAS
    people = [0] * NUM_CAMERAS
    latencies = []

    start = time.perf_counter()
    print(f"\nTesting resolution {size}x{size} for {RUN_SECONDS} seconds...")

    while time.perf_counter() - start < RUN_SECONDS:
        frames = []
        camera_ids = []
        timestamps = []

        for i, camera in enumerate(cameras):
            item = camera.take()
            if item is not None:
                seq, frame, captured_at = item
                frames.append(frame)
                camera_ids.append(i)
                timestamps.append(captured_at)

        if not frames:
            time.sleep(0.001)
            continue

        inference_start = time.perf_counter()
        latencies.extend(
            [(inference_start - t) * 1000 for t in timestamps]
        )

        predictions = model.predict(
            frames,
            device=0,
            imgsz=size,
            half=False,
            verbose=False
        )
        torch.cuda.synchronize()

        for camera_id, prediction in zip(camera_ids, predictions):
            processed[camera_id] += 1
            people[camera_id] += sum(
                1 for box in prediction.boxes
                if int(box.cls[0]) == 0
            )

    elapsed = time.perf_counter() - start
    total_processed = sum(processed)
    total_produced = sum(c.produced for c in cameras)
    total_overwritten = sum(c.overwritten for c in cameras)

    row = {
        "resolution": size,
        "elapsed": elapsed,
        "fps": total_processed / elapsed,
        "per_camera": [round(x / elapsed, 2) for x in processed],
        "produced": total_produced,
        "processed": total_processed,
        "overwritten": total_overwritten,
        "people": people,
        "avg_delay": sum(latencies) / len(latencies) if latencies else 0,
        "max_delay": max(latencies) if latencies else 0
    }
    results_summary.append(row)

    print(f"Resolution: {size}x{size}")
    print(f"Aggregate FPS: {row['fps']:.2f}")
    print(f"Per-camera FPS: {row['per_camera']}")
    print(f"Frames produced: {total_produced}")
    print(f"Frames processed: {total_processed}")
    print(f"Frames overwritten: {total_overwritten}")
    print(f"Person detections: {people}")
    print(f"Average capture-to-inference-start delay: {row['avg_delay']:.2f} ms")
    print(f"Maximum delay: {row['max_delay']:.2f} ms")

for camera in cameras:
    camera.stop()

print("\n========== RESOLUTION COMPARISON ==========")
for row in results_summary:
    print(
        f"{row['resolution']}x{row['resolution']}: "
        f"{row['fps']:.2f} aggregate FPS | "
        f"{row['per_camera']} per camera | "
        f"{row['overwritten']} overwritten"
    )

print("\nGPU:", torch.cuda.get_device_name(0))
print("Benchmark completed.")
