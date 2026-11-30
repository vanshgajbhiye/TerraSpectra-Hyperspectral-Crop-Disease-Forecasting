def estimate_risk(temperature, humidity, rainfall, disease_history=False):
    """
    Educational risk indicator, not a validated epidemiological forecast.
    Replace/tune this rule with local crop-specific disease surveillance data.
    """
    score = 0
    if 20 <= temperature <= 30:
        score += 25
    elif 16 <= temperature <= 34:
        score += 12
    if humidity >= 85:
        score += 35
    elif humidity >= 70:
        score += 22
    elif humidity >= 60:
        score += 10
    if rainfall >= 20:
        score += 25
    elif rainfall >= 5:
        score += 15
    if disease_history:
        score += 15
    score = min(score, 100)
    level = "High" if score >= 65 else "Moderate" if score >= 35 else "Low"
    return score, level

def advice_for(disease, risk_level):
    tips = {
        "Healthy": "Continue routine scouting. Keep records and avoid unnecessary spraying.",
        "Early Stress (demo class)": "Inspect the crop and verify with a qualified agronomist; stress is not proof of disease.",
        "Possible Disease (demo class)": "Inspect nearby plants, improve field monitoring and confirm the diagnosis with a plant-health expert."
    }
    general = {
        "High": "Check the field soon, monitor leaf wetness and follow locally approved crop-protection guidance.",
        "Moderate": "Increase scouting frequency and record weather and symptom changes.",
        "Low": "Continue regular monitoring and maintain good crop hygiene."
    }
    return tips.get(disease, "Confirm the result with field observations and an agricultural expert.") + " " + general[risk_level]
