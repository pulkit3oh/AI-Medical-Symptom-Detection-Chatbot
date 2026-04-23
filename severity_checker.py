def check_emergency(symptoms_text):
    symptoms_text = symptoms_text.lower()

    danger_keywords = [
        "blood vomit", "vomiting blood", "blackout",
        "unconscious", "chest pain", "seizure",
        "difficulty breathing", "severe bleeding"
    ]

    for keyword in danger_keywords:
        if keyword in symptoms_text:
            return True

    return False