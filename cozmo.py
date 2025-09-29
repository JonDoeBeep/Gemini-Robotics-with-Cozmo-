import math
import base64
import json
from collections import deque
from queue import Queue, Empty
from typing import Any, Mapping
import threading
import tkinter as tk
from tkinter import scrolledtext
import numpy as np
import cv2 as cv
import pycozmo as pc
import google.generativeai as genai
from pathlib import Path

COLOR_IMG = True

from config import GEMINI_API_KEY

model = None

def setup_gemini():
    """Setup Gemini with API key"""
    global model
    if GEMINI_API_KEY and GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE":
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-robotics-er-1.5-preview')
        return True
    else:
        print("no gem key set")
        return False

# head angle and lift height
LIN_INC = 20
ANG_INC = math.radians(20)
HEAD_INC = math.radians(2)
LIFT_INC = 5

# Global robot state
IMG_QUEUE = Queue()
LATEST_IMAGE = None
COZMO_CLIENT = None

MAX_MEMORY_TURNS = 64
CHAT_MEMORY = deque(maxlen=MAX_MEMORY_TURNS * 2)
CHAT_MEMORY_LOCK = threading.RLock()

RECENT_MEMORY_TURNS = 6
VALID_MEMORY_ROLES = {"user", "model"}

CONTEXT_FILE_PATH = Path(__file__).with_name("cozmo_context.jsonl")


def load_chat_memory_from_file():
    """Load persisted chat memory from disk into the in-memory deque."""
    if not CONTEXT_FILE_PATH.exists():
        return

    try:
        with CONTEXT_FILE_PATH.open("r", encoding="utf-8") as fp:
            lines = fp.readlines()
    except Exception as err:
        print(f"Unable to load chat memory from {CONTEXT_FILE_PATH.name}: {err}")
        return

    parsed_entries: list[dict[str, str]] = []
    for line in lines[-(MAX_MEMORY_TURNS * 2):]:
        text = line.strip()
        if not text:
            continue
        try:
            entry = json.loads(text)
        except json.JSONDecodeError:
            continue

        if not isinstance(entry, dict):
            continue

        role = entry.get("role")
        content = entry.get("content")
        if isinstance(role, str) and isinstance(content, str) and role in VALID_MEMORY_ROLES:
            parsed_entries.append({"role": role, "content": content})

    while parsed_entries and parsed_entries[0]["role"] != "user":
        parsed_entries.pop(0)

    trimmed_entries = parsed_entries[-(MAX_MEMORY_TURNS * 2):]

    with CHAT_MEMORY_LOCK:
        CHAT_MEMORY.clear()
        CHAT_MEMORY.extend(trimmed_entries)


def append_memory_entry(role: str, content: str):
    """Append a memory entry in-memory and persist it to disk."""
    entry = {"role": role, "content": content}
    with CHAT_MEMORY_LOCK:
        CHAT_MEMORY.append(entry)
        try:
            with CONTEXT_FILE_PATH.open("a", encoding="utf-8") as fp:
                json.dump(entry, fp, ensure_ascii=False)
                fp.write("\n")
        except Exception as err:
            print(f"Unable to persist chat memory to {CONTEXT_FILE_PATH.name}: {err}")

        # avoid unbounded growth
        if len(CHAT_MEMORY) == CHAT_MEMORY.maxlen:
            try:
                with CONTEXT_FILE_PATH.open("w", encoding="utf-8") as fp:
                    for existing in CHAT_MEMORY:
                        json.dump(existing, fp, ensure_ascii=False)
                        fp.write("\n")
            except Exception as err:
                print(f"Unable to rewrite chat memory file: {err}")


def get_recent_memory_snapshot() -> list[dict[str, str]]:
    """Return the most recent turns for prompting Gemini."""
    limit = RECENT_MEMORY_TURNS * 2
    with CHAT_MEMORY_LOCK:
        recent_entries = list(CHAT_MEMORY)[-limit:] if limit else list(CHAT_MEMORY)

    start_index = 0
    while start_index < len(recent_entries) and recent_entries[start_index]["role"] != "user":
        start_index += 1

    return recent_entries[start_index:]


load_chat_memory_from_file()

class CozmoController:
    def __init__(self):
        self.lin_velocity = 0
        self.ang_velocity = 0
        self.head_tilt = (pc.MAX_HEAD_ANGLE.radians - pc.MIN_HEAD_ANGLE.radians) * 0.1
        self.head_light = False
        self.lift_height = pc.MIN_LIFT_HEIGHT.mm
        self.client = None
        self._ctx_manager = None
        self._lock = threading.RLock()

    def connect(self):
        """Connect to Cozmo"""
        # pc.connect() ret context man
        with self._lock:
            self._ctx_manager = pc.connect()
            self.client = self._ctx_manager.__enter__()
            return self.client

    def disconnect(self):
        """Disconnect from Cozmo"""
        with self._lock:
            if self._ctx_manager:
                self._ctx_manager.__exit__(None, None, None)
                self._ctx_manager = None
                self.client = None

    def _drive_linear(self, distance_mm: float, speed: float) -> str:
        """Drive a specific distance in mm using mm/s wheel speeds."""
        with self._lock:
            if not self.client:
                return "Not connected to Cozmo"

            speed = abs(float(speed))
            distance = float(distance_mm)
            if speed <= 0:
                return "Speed must be positive"

            duration = abs(distance) / speed if speed else 0.0
            if duration <= 0:
                self.client.stop_all_motors()
                return "No movement requested"

            direction = 1.0 if distance >= 0 else -1.0
            self.client.drive_wheels(
                lwheel_speed=direction * speed,
                rwheel_speed=direction * speed,
                duration=duration,
            )
            self.client.stop_all_motors()
            movement = "forward" if direction > 0 else "backward"
            return f"Moved {movement} {abs(distance):.1f} mm"

    def _turn_in_place(self, angle_degrees: float, speed: float) -> str:
        """Rotate in place by a specific angle in degrees."""
        with self._lock:
            if not self.client:
                return "Not connected to Cozmo"

            speed = abs(float(speed))
            angle = float(angle_degrees)
            if speed <= 0:
                return "Speed must be positive"

            track_width = pc.TRACK_WIDTH.mm
            if track_width <= 0:
                return "Invalid track width"

            # Angular velocity in degrees/sec for in-place spin.
            angular_speed_deg = (2 * speed / track_width) * (180.0 / math.pi)
            if angular_speed_deg <= 0:
                return "Unable to compute turn rate"

            duration = abs(angle) / angular_speed_deg
            if duration <= 0:
                self.client.stop_all_motors()
                return "No turn requested"

            direction = 1.0 if angle >= 0 else -1.0
            self.client.drive_wheels(
                lwheel_speed=-direction * speed,
                rwheel_speed=direction * speed,
                duration=duration,
            )
            self.client.stop_all_motors()
            rotation = "left" if direction > 0 else "right"
            return f"Turned {rotation} {abs(angle):.1f} degrees"

    def move_forward(self, distance_mm: float, speed: float = 50.0):
        """Move Cozmo forward by distance in millimeters."""
        return self._drive_linear(distance_mm, speed)

    def move_backward(self, distance_mm: float, speed: float = 50.0):
        """Move Cozmo backward by distance in millimeters."""
        return self._drive_linear(-abs(distance_mm), speed)

    def turn_left(self, angle_degrees: float, speed: float = 50.0):
        """Turn Cozmo left by angle in degrees."""
        return self._turn_in_place(abs(angle_degrees), speed)

    def turn_right(self, angle_degrees: float, speed: float = 50.0):
        """Turn Cozmo right by angle in degrees."""
        return self._turn_in_place(-abs(angle_degrees), speed)

    def stop(self):
        """Stop all movement"""
        with self._lock:
            if self.client:
                self.client.stop_all_motors()
                return "Stopped all movement"
            return "Not connected to Cozmo"

    def set_head_angle(self, angle_degrees: float):
        """Set head angle in degrees"""
        with self._lock:
            if self.client:
                angle_rad = math.radians(angle_degrees)
                angle_rad = max(pc.MIN_HEAD_ANGLE.radians, min(pc.MAX_HEAD_ANGLE.radians, angle_rad))
                self.client.set_head_angle(angle_rad)
                self.head_tilt = angle_rad
                return f"Set head angle to {math.degrees(angle_rad):.1f} degrees"
            return "Not connected to Cozmo"

    def set_lift_height(self, height_mm: float):
        """Set lift height in mm"""
        with self._lock:
            if self.client:
                height_mm = max(pc.MIN_LIFT_HEIGHT.mm, min(pc.MAX_LIFT_HEIGHT.mm, height_mm))
                self.client.set_lift_height(height=height_mm)
                self.lift_height = height_mm
                return f"Set lift height to {height_mm:.1f} mm"
            return "Not connected to Cozmo"

    def toggle_head_light(self):
        """Toggle head light on/off"""
        with self._lock:
            if self.client:
                self.head_light = not self.head_light
                self.client.set_head_light(enable=self.head_light)
                return f"Head light {'on' if self.head_light else 'off'}"
            return "Not connected to Cozmo"

    def get_camera_image(self):
        """Get latest camera image as base64"""
        global LATEST_IMAGE
        if LATEST_IMAGE is not None:
            _, buffer = cv.imencode('.jpg', LATEST_IMAGE)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            return image_base64
        return None

controller = CozmoController()

GEMINI_FUNCTION_DECLARATIONS = [
    {
        "name": "move_forward",
        "description": "Drive Cozmo forward at a given speed.",
        "parameters": {
            "type": "object",
            "properties": {
                "distance_mm": {
                    "type": "number",
                    "description": "Distance to travel in millimeters (required)."
                },
                "speed": {
                    "type": "number",
                    "description": "Wheel speed in millimeters per second (default 50)."
                }
            },
            "required": ["distance_mm"]
        }
    },
    {
        "name": "move_backward",
        "description": "Drive Cozmo backward at a given speed.",
        "parameters": {
            "type": "object",
            "properties": {
                "distance_mm": {
                    "type": "number",
                    "description": "Distance to travel in millimeters (required)."
                },
                "speed": {
                    "type": "number",
                    "description": "Wheel speed in millimeters per second (default 50)."
                }
            },
            "required": ["distance_mm"]
        }
    },
    {
        "name": "turn_left",
        "description": "Rotate Cozmo in place to the left.",
        "parameters": {
            "type": "object",
            "properties": {
                "angle_degrees": {
                    "type": "number",
                    "description": "Angle to turn left, in degrees (required)."
                },
                "speed": {
                    "type": "number",
                    "description": "Turn speed in millimeters per second (default 50)."
                }
            },
            "required": ["angle_degrees"]
        }
    },
    {
        "name": "turn_right",
        "description": "Rotate Cozmo in place to the right.",
        "parameters": {
            "type": "object",
            "properties": {
                "angle_degrees": {
                    "type": "number",
                    "description": "Angle to turn right, in degrees (required)."
                },
                "speed": {
                    "type": "number",
                    "description": "Turn speed in millimeters per second (default 50)."
                }
            },
            "required": ["angle_degrees"]
        }
    },
    {
        "name": "stop",
        "description": "Stop all wheel movement immediately.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "set_head_angle",
        "description": "Set Cozmo's head angle in degrees.",
        "parameters": {
            "type": "object",
            "properties": {
                "angle_degrees": {
                    "type": "number",
                    "description": "Target head angle in degrees (range -25 to 44)."
                }
            },
            "required": ["angle_degrees"]
        }
    },
    {
        "name": "set_lift_height",
        "description": "Raise or lower Cozmo's lift to a specific height.",
        "parameters": {
            "type": "object",
            "properties": {
                "height_mm": {
                    "type": "number",
                    "description": "Lift height in millimeters (0 to 180)."
                }
            },
            "required": ["height_mm"]
        }
    },
    {
        "name": "toggle_head_light",
        "description": "Toggle Cozmo's head light on or off.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "get_camera_image",
        "description": "Return the most recent camera frame as base64.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "analyze_scene",
        "description": "Use Gemini vision to describe what Cozmo currently sees.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }
]

GEMINI_TOOLS = [{"function_declarations": GEMINI_FUNCTION_DECLARATIONS}]

# Sharp params

SHARP_AMOUNT = 0.7
SHARP_GAMMA = 3.0

# NOTE: This could (should?) be used with cv.filter2D() in place of unsharp masking
# However, controlling the amount of sharpening is hard.
# UNSHARP_KERNEL = -1 / 256 * np.array([[1, 4, 6, 4, 1],
#                                       [4, 16, 24, 16, 4],
#                                       [6, 24, -476, 24, 6],
#                                       [4, 16, 24, 16, 4],
#                                       [1, 4, 6, 4, 1]])




def analyze_scene_with_gemini():
    """Analyze current camera image with Gemini"""
    image_b64 = controller.get_camera_image()
    if not image_b64:
        return "No camera image available for analysis"

    try:
        image_bytes = base64.b64decode(image_b64)
        prompt = (
            "Point to no more than 10 items in the image. The label returned should be an "
            "identifying name for the object detected. The answer should follow the json format: "
            "[{\"point\": <point>, \"label\": <label1>} , ...]. The points are in [y, x] format "
            "normalized to 0-1000."
        )

        response = model.generate_content(
            [
                {"inline_data": {"mime_type": "image/jpeg", "data": image_bytes}},
                {"text": prompt},
            ],
            generation_config={"temperature": 0.5},
        )
        return f"Scene Analysis: {response.text}"
    except Exception as e:
        return f"Error analyzing scene: {str(e)}"


def execute_gemini_tool(name: str, arguments: Mapping[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Execute a Gemini-declared tool and return a structured response plus summary."""
    args = dict(arguments or {})
    status = "ok"
    message = ""
    data: dict[str, Any] | None = None

    try:
        if name == "move_forward":
            if "distance_mm" not in args:
                raise KeyError("distance_mm")
            distance = float(args["distance_mm"])
            speed = float(args.get("speed", 50))
            message = controller.move_forward(distance, speed)
        elif name == "move_backward":
            if "distance_mm" not in args:
                raise KeyError("distance_mm")
            distance = float(args["distance_mm"])
            speed = float(args.get("speed", 50))
            message = controller.move_backward(distance, speed)
        elif name == "turn_left":
            if "angle_degrees" not in args:
                raise KeyError("angle_degrees")
            angle = float(args["angle_degrees"])
            speed = float(args.get("speed", 50))
            message = controller.turn_left(angle, speed)
        elif name == "turn_right":
            if "angle_degrees" not in args:
                raise KeyError("angle_degrees")
            angle = float(args["angle_degrees"])
            speed = float(args.get("speed", 50))
            message = controller.turn_right(angle, speed)
        elif name == "stop":
            message = controller.stop()
        elif name == "set_head_angle":
            angle = float(args["angle_degrees"])
            message = controller.set_head_angle(angle)
        elif name == "set_lift_height":
            height = float(args["height_mm"])
            message = controller.set_lift_height(height)
        elif name == "toggle_head_light":
            message = controller.toggle_head_light()
        elif name == "get_camera_image":
            image_b64 = controller.get_camera_image()
            if image_b64:
                data = {"image_base64": image_b64}
                message = f"Camera image captured (base64 length: {len(image_b64)})"
            else:
                status = "empty"
                message = "No camera image available"
        elif name == "analyze_scene":
            message = analyze_scene_with_gemini()
        else:
            status = "error"
            message = f"Unknown tool: {name}"
    except KeyError as missing:
        status = "error"
        message = f"Missing required argument: {missing}"
    except Exception as exc:
        status = "error"
        message = f"Error executing {name}: {exc}"

    response_payload: dict[str, Any] = {"status": status, "message": message}
    if data is not None:
        response_payload["data"] = data

    summary_prefix = "✅" if status == "ok" else "⚠️"
    return response_payload, f"{summary_prefix} {message}"

def on_camera_img(cli, image):
    """
    Process camera images for display and AI analysis
    """
    global IMG_QUEUE, LATEST_IMAGE

    orig_img = np.array(image)

    if orig_img.shape[-1] == 3:
        orig_img = cv.cvtColor(orig_img, cv.COLOR_RGB2BGR)

    resized_img = cv.resize(orig_img, None, fx=2, fy=2, interpolation=cv.INTER_LANCZOS4)

    # kill noise
    blurred_img = cv.GaussianBlur(resized_img, (3, 3), 0)
    sharp_img = cv.addWeighted(resized_img, 1 + SHARP_AMOUNT, blurred_img,
                               -SHARP_AMOUNT, gamma=SHARP_GAMMA)

    LATEST_IMAGE = sharp_img.copy()
    IMG_QUEUE.put(sharp_img)

def stop_all(cli, state):
    """
    Emergency stop function for safety
    """
    if state:
        cli.stop_all_motors()
        controller.lin_velocity = 0
        controller.ang_velocity = 0
        print("Emergency stop activated!")

def process_natural_language_command(command: str):
    """Process natural language commands with Gemini"""
    if not model:
        final_text = "❌ Gemini AI not configured. Please set your API key."
        append_memory_entry("user", command)
        append_memory_entry("model", final_text)
        return final_text

    final_text = ""
    try:
        image_b64 = controller.get_camera_image()
        user_parts: list[dict[str, Any]] = []
        if image_b64:
            image_bytes = base64.b64decode(image_b64)
            user_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_bytes}})

        instruction = (
            "You are Cozmo, a friendly robot assistant. Respond conversationally, "
            "explain what you're doing, and call the provided functions whenever the user "
            "asks you to perform an action."
            "\nAvailable functions: move_forward, move_backward, turn_left, turn_right, stop, "
            "set_head_angle, set_lift_height, toggle_head_light, get_camera_image, analyze_scene."
            "\nMovement commands must include explicit distances or angles: "
            "move_forward/move_backward require distance_mm, turn_left/turn_right require angle_degrees."
            f"\n\nUser command: {command}"
        )
        user_parts.append({"text": instruction})

        memory_snapshot = get_recent_memory_snapshot()

        conversation: list[Any] = [
            {
                "role": entry["role"],
                "parts": [{"text": entry["content"]}],
            }
            for entry in memory_snapshot
        ]
        conversation.append({"role": "user", "parts": user_parts})
        tool_summaries: list[str] = []

        generation_config = {"temperature": 0.5}
        tool_config = {"function_calling_config": {"mode": "AUTO"}}

        max_iterations = 6
        response = None
        loop_exhausted_without_tools = False

        for _ in range(max_iterations):
            response = model.generate_content(
                conversation,
                tools=GEMINI_TOOLS,
                generation_config=generation_config,
                tool_config=tool_config,
            )

            if not response.candidates:
                break

            candidate = response.candidates[0]
            conversation.append(candidate.content)

            function_calls = [
                getattr(part, "function_call")
                for part in getattr(candidate.content, "parts", [])
                if getattr(part, "function_call", None)
            ]

            if not function_calls:
                break

            tool_response_parts: list[dict[str, Any]] = []

            for function_call in function_calls:
                args_obj = getattr(function_call, "args", {})
                if hasattr(args_obj, "items"):
                    call_args = dict(args_obj.items())
                elif isinstance(args_obj, Mapping):
                    call_args = dict(args_obj)
                else:
                    call_args = {}

                payload, summary = execute_gemini_tool(function_call.name, call_args)
                tool_summaries.append(summary)
                tool_response_parts.append(
                    {
                        "function_response": {
                            "name": function_call.name,
                            "response": payload,
                        }
                    }
                )

            conversation.append(
                {
                    "role": "tool",
                    "parts": tool_response_parts,
                }
            )
        else:
            if not tool_summaries:
                loop_exhausted_without_tools = True

        if loop_exhausted_without_tools:
            final_text = "Limits hit."
        else:
            final_text = (response.text or "").strip() if response else ""
            if tool_summaries:
                summary_block = "\n".join(tool_summaries)
                final_text = f"{final_text}\n\n{summary_block}" if final_text else summary_block

            if not final_text:
                final_text = "Command processed."
    except Exception as e:
        final_text = f"Error processing command: {str(e)}"

    append_memory_entry("user", command)
    append_memory_entry("model", final_text)

    return final_text

class ChatWindow:
    """Simple Tkinter UI for chatting with Cozmo."""

    def __init__(self, stop_event: threading.Event):
        self.stop_event = stop_event
        self.root = tk.Tk()
        self.root.title("COZMOCHAT")
        self.root.geometry("520x540")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.output = scrolledtext.ScrolledText(self.root, wrap=tk.WORD, state="disabled", font=("Segoe UI", 11))
        self.output.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 6))

        entry_frame = tk.Frame(self.root)
        entry_frame.pack(fill=tk.X, padx=12, pady=(0, 12))

        self.entry = tk.Entry(entry_frame, font=("Segoe UI", 11))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", self.on_send)

        send_button = tk.Button(entry_frame, text="Send", command=self.on_send)
        send_button.pack(side=tk.LEFT, padx=(8, 0))

    def append_message(self, speaker: str, message: str):
        self.output.configure(state="normal")
        self.output.insert(tk.END, f"{speaker}: {message}\n")
        self.output.configure(state="disabled")
        self.output.see(tk.END)

    def on_send(self, event=None):
        if self.stop_event.is_set():
            return

        user_text = self.entry.get().strip()
        if not user_text:
            return

        self.entry.delete(0, tk.END)
        self.append_message("You", user_text)

        threading.Thread(
            target=self._handle_user_message,
            args=(user_text,),
            daemon=True,
        ).start()

    def _handle_user_message(self, message: str):
        try:
            reply = process_natural_language_command(message)
        except Exception as exc:
            reply = f"Error: {exc}"

        if not self.stop_event.is_set():
            self.root.after(0, lambda: self.append_message("Cozmo", reply))

    def on_close(self):
        self.stop_event.set()
        self.root.quit()

    def run(self):
        self.root.mainloop()

def run_camera_display(stop_event: threading.Event):
    """Run camera display loop in a dedicated thread."""
    while not stop_event.is_set():
        try:
            img = IMG_QUEUE.get(timeout=0.1)
            cv.imshow('Cozmo Camera', img)
            IMG_QUEUE.task_done()

            if cv.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break

        except Empty:
            continue
        except Exception as e:
            print(f"Camera display error: {e}")
            stop_event.set()
            break


def setup_cozmo():
    """Initialize Cozmo connection and setup"""
    print("🔌 Connecting to Cozmo...")
    
    try:
        # Connect to Cozmo
        cli = controller.connect()
        
        # Initial setup
        cli.set_head_angle(controller.head_tilt)
        cli.enable_camera(enable=True, color=COLOR_IMG)
        cli.set_lift_height(height=controller.lift_height)
        
        # Add event handlers
        cli.add_handler(pc.event.EvtNewRawCameraImage, on_camera_img)
        cli.add_handler(pc.event.EvtCliffDetectedChange, stop_all)
        cli.add_handler(pc.event.EvtRobotPickedUpChange, stop_all)
        
        print("Cozmo connected successfully!")
        return cli
        
    except Exception as e:
        print(f"Failed to connect to Cozmo: {e}")
        return None


def cleanup_runtime(cli, verbose: bool = False):
    """Reset Cozmo and release local resources."""
    global LATEST_IMAGE

    if cli:
        try:
            cli.stop_all_motors()
            cli.set_lift_height(height=pc.MIN_LIFT_HEIGHT.mm)
            cli.set_head_angle(pc.MIN_HEAD_ANGLE.radians)
        except Exception as exc:
            if verbose:
                print(f"Error while stopping Cozmo: {exc}")
        finally:
            controller.disconnect()

    cv.destroyAllWindows()

    while True:
        try:
            IMG_QUEUE.get_nowait()
            IMG_QUEUE.task_done()
        except Empty:
            break
        except Exception:
            break

    LATEST_IMAGE = None

def main():
    """Main application entry point."""
    print("Starting Cozmo...")

    if not setup_gemini():
        print("Running without LAM")

    cli = setup_cozmo()
    if not cli:
        return

    stop_event = threading.Event()
    camera_thread = threading.Thread(
        target=run_camera_display,
        name="CozmoCameraDisplay",
        args=(stop_event,),
        daemon=True,
    )
    camera_thread.start()

    chat_ui = ChatWindow(stop_event)

    try:
        chat_ui.run()
    except KeyboardInterrupt:
        print("\nStop requested...")
        stop_event.set()
    finally:
        stop_event.set()
        camera_thread.join(timeout=2.0)
        cleanup_runtime(cli)

if __name__ == "__main__":
    print("Running...")
    main()