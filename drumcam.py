import threading
from time import sleep

from gpiozero import OutputDevice
from picamera2 import Picamera2, Preview

# Initialize Camera
picam2 = Picamera2()
picam2.start_preview(Preview.QTGL)
picam2.start()

# Pin Definitions
IN1 = OutputDevice(23)
IN2 = OutputDevice(24)
IN3 = OutputDevice(25)
IN4 = OutputDevice(8)

# Define step sequence for the motor
step_sequence = [
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [1, 0, 0, 1]
]

# Constants
STEPS_PER_REVOLUTION = 2048 * 5  # Full revolution steps
DEGREES_PER_STEP = 360 / STEPS_PER_REVOLUTION  # Degrees per step
DELAY_TIME = 0.001  # Delay between motor steps

def set_step(w1, w2, w3, w4):
    """Set motor step sequence"""
    IN1.value = w1
    IN2.value = w2
    IN3.value = w3
    IN4.value = w4

def step_motor(degrees, direction):
    """Rotate motor by a specific number of degrees"""
    # steps = int(degrees / DEGREES_PER_STEP)
    steps = degrees
    print("Steps:", steps)
    for _ in range(steps):
        for step in (step_sequence if direction > 0 else reversed(step_sequence)):
            set_step(*step)
            sleep(DELAY_TIME)
    return steps

def continuous_rotation(direction):
    """Rotate motor continuously until interrupted"""
    try:
        while True:
            for step in (step_sequence if direction > 0 else reversed(step_sequence)):
                set_step(*step)
                sleep(DELAY_TIME)
    except KeyboardInterrupt:
        print("\nContinuous rotation stopped by user.")
        cleanup()

def capture_image(label):
    """Thread target: capture an image with a given label"""
    image_filename = f"image_{label}.jpg"
    picam2.capture_file(image_filename)
    print(f"Image captured: {image_filename}")

def capture_image_async(label):
    """Start image capture in a separate thread"""
    thread = threading.Thread(target=capture_image, args=(label,))
    thread.start()

def cleanup():
    """Stop motor and clean up GPIO"""
    set_step(0, 0, 0, 0)
    print("Motor stopped and GPIO cleaned up.")

# Main loop
try:
    while True:
        degree_interval = int(input("Enter interval (in step): "))
        mode = "1"
            direction = 1

        if mode == "1":
            degree_total = 0
            capture_image(f"{degree_total}_step_rotation")
            while degree_total < 9800:
                step_motor(degree_interval, direction)
                degree_total += degree_interval
                print(f"Rotating {degree_interval} steps from {degree_total}...")
                capture_image(f"{degree_total}_step_rotation")
        elif mode == "2":
            print("taking image in before rotation.....")
            capture_image("before_step_rotation")
            step_motor(degree_interval, direction)
            capture_image(f"{degree_interval}_step_rotation")

except KeyboardInterrupt:
    print("\nProgram stopped by user.")
    cleanup()
