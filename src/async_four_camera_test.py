import cv2
import torch
import time
import threading
from ultralytics import YOLO

VIDEO = "datasets/videos/test.mp4"
NUM_CAMERAS = 4
TARGET_FPS = 17.14
IMAGE_SIZE = 640
RUN_SECONDS = 30

class CameraReader:
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = 0
        self.produced = 0
        self.overwritten = 0
        self.processed = 0
        self.running = True
        self.error = None
        self.thread = threading.Thread(
            target=self.read_loop, daemon=True
        )

    def start(self):
        self.thread.start()

    def read_loop(self):
        cap = cv2.VideoCapture(VIDEO)

        if not cap.isOpened():
            self.error = "Could not open video"
            self.running = False
            return

        interval = 1.0 / TARGET_FPS
        next_time = time.perf_counter()

        while self.running:
            now = time.perf_counter()

            if now < next_time:
                time.sleep(min(next_time - now, 0.005))
                continue

            ok, frame = cap.read()

            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            captured_at = time.perf_counter()

            with self.lock:
                # An unprocessed frame is being replaced
                if self.latest is not None:
                    self.overwritten += 1

                self.sequence += 1
                self.produced += 1

                self.latest = (
                    self.sequence,
                    frame,
                    captured_at
                )

            next_time += interval

            # Avoid rapid catch-up bursts if the reader falls behind
            if time.perf_counter() - next_time > interval:
                next_time = time.perf_counter() + interval

        cap.release()

    def take_latest(self):
        with self.lock:
            if self.latest is None:
                return None

            item = self.latest
            self.latest = None
            return item

    def reset_stats(self):
        with self.lock:
            self.produced = 0
            self.overwritten = 0
            self.processed = 0
            self.latest = None

    def stop(self):
        self.running = False
        self.thread.join(timeout=3)


print("Loading YOLO11 Nano...")
model = YOLO("yolo11n.pt")

print("Starting four paced camera readers...")
cameras = [CameraReader(i + 1) for i in range(NUM_CAMERAS)]

for camera in cameras:
    camera.start()

time.sleep(1)

# GPU warm-up using one unique frame from each camera
warmup_frames = []

for camera in cameras:
    item = camera.take_latest()
    if item is not None:
        warmup_frames.append(item[1])

if warmup_frames:
    model.predict(
        warmup_frames,
        device=0,
        imgsz=IMAGE_SIZE,
        verbose=False
    )
    torch.cuda.synchronize()

# Exclude warm-up from benchmark statistics
for camera in cameras:
    camera.reset_stats()

processed = [0] * NUM_CAMERAS
person_counts = [0] * NUM_CAMERAS
latencies = []

inference_seconds = 0.0
start = time.perf_counter()

print(f"\nRunning {NUM_CAMERAS} cameras at {TARGET_FPS} FPS each")
print(f"Duration: {RUN_SECONDS} seconds\n")

try:
    while time.perf_counter() - start < RUN_SECONDS:
        frames = []
        camera_ids = []
        capture_times = []

        for i, camera in enumerate(cameras):
            item = camera.take_latest()

            if item is not None:
                seq, frame, captured_at = item
                frames.append(frame)
                camera_ids.append(i)
                capture_times.append(captured_at)

        if not frames:
            time.sleep(0.001)
            continue

        inference_start = time.perf_counter()

        for captured_at in capture_times:
            latencies.append(
                (inference_start - captured_at) * 1000
            )

        results = model.predict(
            frames,
            device=0,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        torch.cuda.synchronize()
        inference_seconds += time.perf_counter() - inference_start

        for camera_id, result in zip(camera_ids, results):
            processed[camera_id] += 1
            cameras[camera_id].processed += 1

            person_counts[camera_id] += sum(
                1 for box in result.boxes
                if int(box.cls[0]) == 0
            )

except KeyboardInterrupt:
    print("\nBenchmark interrupted.")

elapsed = time.perf_counter() - start

for camera in cameras:
    camera.stop()

total_processed = sum(processed)
total_produced = sum(c.produced for c in cameras)
total_overwritten = sum(c.overwritten for c in cameras)

print("\n========== CORRECTED FOUR-CAMERA RESULTS ==========")
print(f"Duration: {elapsed:.2f} seconds")
print(f"Target input FPS: {TARGET_FPS}")
print(f"Total expected input FPS: {NUM_CAMERAS * TARGET_FPS:.2f}")
print(f"Frames produced: {total_produced}")
print(f"Frames processed: {total_processed}")
print(f"Frames overwritten before inference: {total_overwritten}")
print(f"Aggregate unique-frame inference FPS: {total_processed / elapsed:.2f}")
print("Per-camera inference FPS:",
      [round(x / elapsed, 2) for x in processed])
print("Person detections:", person_counts)

if latencies:
    print(f"Average capture-to-inference-start delay: {sum(latencies)/len(latencies):.2f} ms")
    print(f"Maximum capture-to-inference-start delay: {max(latencies):.2f} ms")

print(f"Inference execution time: {inference_seconds:.2f} seconds")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"GPU allocated memory: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
print(f"GPU peak memory: {torch.cuda.max_memory_allocated(0)/1024**2:.2f} MB")

print("\nPer-camera statistics:")
for i, camera in enumerate(cameras):
    pending = 1 if camera.latest is not None else 0
    print(
        f"Camera {i+1}: "
        f"Produced={camera.produced}, "
        f"Processed={processed[i]}, "
        f"Overwritten={camera.overwritten}, "
        f"Pending={pending}, "
        f"Error={camera.error}"
    )

print("\nBenchmark completed.")
