def format_for_tts(diagnosis: dict) -> str:
    """
    Convert structured diagnostic output into
    concise, automotive-grade spoken feedback.
    """

    engine = diagnosis.get("Engine Diagnosis", "Normal")
    brake = diagnosis.get("Brake Diagnosis", "Normal")
    steering = diagnosis.get("Steering Diagnosis", "Normal")
    recovery = diagnosis.get("Recovery / Maintenance Actions", "No immediate action required.")
    urgency = diagnosis.get("Overall Urgency", "Unknown")

    message = f"""
Vehicle diagnostic update.

Engine status: {engine}.
Brake system status: {brake}.
Steering system status: {steering}.

Recommended maintenance actions: {recovery}.

Overall urgency level: {urgency}.
"""

    # Clean spacing for smooth TTS delivery
    return " ".join(message.split())

