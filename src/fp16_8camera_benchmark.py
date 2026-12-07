import cv2
import torch
import time
import threading
from ultralytics import YOLO

VIDEO = "datasets/videos/test.mp4"
NUM_CAMERAS = 8
TARGET_FPS = 17.14
RUN_SECONDS = 300
IMAGE_SIZE = 416

class Camera:
    def __init__(self, camera_id):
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
                self.latest = (
                    self.produced,
                    frame,
                    time.perf_counter()
                )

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

# FP16 warm-up
warmup = []
for camera in cameras:
    item = camera.take()
    if item is not None:
        warmup.append(item[1])

if warmup:
    model.predict(
        warmup,
        device=0,
        imgsz=IMAGE_SIZE,
        half=True,
        verbose=False
    )
    torch.cuda.synchronize()

for camera in cameras:
    camera.reset()

processed = [0] * NUM_CAMERAS
people = [0] * NUM_CAMERAS
latencies = []

start = time.perf_counter()
print("\nRunning FP16 benchmark at 416x416 for 30 seconds...")

try:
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
            imgsz=IMAGE_SIZE,
            half=True,
            verbose=False
        )
        torch.cuda.synchronize()

        for camera_id, prediction in zip(camera_ids, predictions):
            processed[camera_id] += 1
            people[camera_id] += sum(
                1 for box in prediction.boxes
                if int(box.cls[0]) == 0
            )

except KeyboardInterrupt:
    print("\nBenchmark interrupted.")

elapsed = time.perf_counter() - start

for camera in cameras:
    camera.stop()

produced = sum(c.produced for c in cameras)
overwritten = sum(c.overwritten for c in cameras)
total_processed = sum(processed)

print("\n========== FP16 RESULTS ==========")
print(f"Duration: {elapsed:.2f} seconds")
print(f"Frames produced: {produced}")
print(f"Frames processed: {total_processed}")
print(f"Frames overwritten: {overwritten}")
print(f"Aggregate FPS: {total_processed / elapsed:.2f}")
print("Per-camera FPS:", [round(x / elapsed, 2) for x in processed])
print("Person detections:", people)

if latencies:
    print(f"Average capture-to-inference-start delay: {sum(latencies)/len(latencies):.2f} ms")
    print(f"Maximum delay: {max(latencies):.2f} ms")

print("GPU:", torch.cuda.get_device_name(0))
print(f"GPU allocated memory: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
print(f"GPU peak memory: {torch.cuda.max_memory_allocated(0)/1024**2:.2f} MB")
print("Benchmark completed.")


