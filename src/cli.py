import json
import sys
from src.pipeline import run_diagnostics

sensor_data = json.loads(sys.argv[1])
print(run_diagnostics(sensor_data))
