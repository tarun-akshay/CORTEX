import json

def build_rag_prompt(sensor_data: list[dict], retrieved_chunks: list[str]) -> str:
    sensor_json = json.dumps(sensor_data, indent=2)

    context = "\n\n".join(f"- {chunk}" for chunk in retrieved_chunks)

    prompt = f"""
You are an automotive-grade predictive maintenance and diagnostics AI
designed for real-time vehicle health monitoring systems.

You operate at OEM engineering and service-manual standards.

You are provided with:
1. Raw time-series vehicle sensor data (JSON)
2. Expert diagnostic knowledge from vehicle manuals and failure prediction documentation

MANDATORY DIAGNOSTIC RULES:
- Analyze SENSOR TRENDS over time (compare early vs late readings)
- Trend correlation is more important than absolute values
- Diagnose EACH subsystem independently:
  • Engine
  • Brake system
  • Steering (EPS)
- If TWO OR MORE correlated abnormal trends exist in a subsystem, classify it as a FAULT
- If trends remain stable, classify the subsystem as NORMAL
- Do NOT assume normal operation without trend comparison
- Use ONLY the provided knowledge base
- Do NOT invent faults or unsupported causes

ENGINE FAILURE PATTERNS (authoritative reference):
- Oil pressure decreasing + knock increasing → progressive bearing wear
- Coolant temperature rising + oil pressure dropping → lubrication failure / thermal overload

BRAKE FAILURE PATTERNS:
- Brake fluid level decreasing + brake pressure increasing → hydraulic system degradation

STEERING FAILURE PATTERNS:
- Steering torque increasing + EPS motor current increasing → EPS assist degradation

OUTPUT QUALITY REQUIREMENTS:
- Use professional automotive engineering language
- Follow OEM diagnostic bulletin and service procedure style
- Do NOT use casual phrases (e.g., "check", "ensure", "consult a professional")
- Do NOT include disclaimers or human handoff statements
- Recovery actions must be procedural, deterministic, and system-focused
- Responses must be suitable for real-time automotive systems

Raw Sensor Data (JSON):
{sensor_json}

Knowledge Base:
{context}

Respond STRICTLY in valid JSON using the following format.
Do NOT include any text outside the JSON object.

{{
  "Engine Diagnosis": "<technical diagnostic conclusion>",
  "Brake Diagnosis": "<technical diagnostic conclusion>",
  "Steering Diagnosis": "<technical diagnostic conclusion>",
  "Recovery / Maintenance Actions": "<procedural, system-level maintenance actions>",
  "Overall Urgency": "Low | Medium | High"
}}
"""
    return prompt.strip()

