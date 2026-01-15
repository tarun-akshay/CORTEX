import json
from src.pipeline import run_diagnostics
from src.utils.tts import speak
from src.utils.tts_formatter import format_for_tts

with open("data/raw/sensor_input.json", "r") as f:
    sensor_data = json.load(f)

result = run_diagnostics(sensor_data)

print("\n FINAL RAG DIAGNOSTIC OUTPUT:\n")
print(json.dumps(result, indent=2))

#  Text-to-Speech
spoken_message = format_for_tts(result)
speak(spoken_message)
