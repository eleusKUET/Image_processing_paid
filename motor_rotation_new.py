from picamera2 import Picamera2, Preview
from time import sleep, time
from gpiozero import OutputDevice
import threading

picam2 = Picamera2()
picam2.start_preview(Preview.QTGL)
picam2.start()

IN1 = OutputDevice(23)
IN2 = OutputDevice(24)
IN3 = OutputDevice(25)
IN4 = OutputDevice(8)

step_sequence = [
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [1, 0, 0, 1],
]

DELAY_TIME = 0.0025
DEBOUNCE_INTERVAL = 1.0
MAX_STEP = 4096  # stop after this many steps

current_step = 0
step_index = 0
direction = 1
running = True
start_time = time()


def set_step(step):
    IN1.value, IN2.value, IN3.value, IN4.value = step


def motor_task():
    global current_step, step_index, running
    try:
        while running and current_step < MAX_STEP:
            set_step(step_sequence[step_index])
            step_index = (step_index + direction) % len(step_sequence)
            current_step += 1
            sleep(DELAY_TIME)
    finally:
        set_step([0, 0, 0, 0])


def camera_task():
    global running
    last_capture_time = 0
    try:
        while running and current_step < MAX_STEP:
            now = time() - start_time
            if now - last_capture_time >= DEBOUNCE_INTERVAL:
                filename = f"image_{now:.1f}s.jpg"
                picam2.capture_file(filename)
                print(f"Captured: {filename}")
                last_capture_time = now
            sleep(0.1)
    except Exception as e:
        print("Camera error:", e)


def cleanup():
    global running
    running = False
    set_step([0, 0, 0, 0])
    for pin in (IN1, IN2, IN3, IN4):
        pin.close()
    print("Program stopped.")


try:
    motor_thread = threading.Thread(target=motor_task)
    camera_thread = threading.Thread(target=camera_task)

    motor_thread.start()
    camera_thread.start()

    print("Running until MAX_STEP is reached. Press Ctrl+C to stop early.")

    motor_thread.join()
    camera_thread.join()
    cleanup()

except KeyboardInterrupt:
    print("\nInterrupted by user.")
    cleanup()
