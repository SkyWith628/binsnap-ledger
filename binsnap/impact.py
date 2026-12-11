"""Impact conversions shown on the dashboard.

The CO2e factor is a deliberately coarse average: FAO's *Food Wastage Footprint*
(2013) estimates ~3.3 Gt CO2e for ~1.3 Gt of food lost or wasted per year,
i.e. about 2.5 kg CO2e per kg. We label every CO2e number in the UI as an
estimate and keep the factor in one place so it can be swapped for
category-specific values later.
"""
from __future__ import annotations

CO2E_PER_KG_FOOD = 2.5  # kg CO2e per kg of food wasted (FAO 2013 average)

REASONS = {
    "overproduction": "Made too much, unsold at close",
    "spoilage": "Expired or spoiled in storage",
    "plate_waste": "Left on customers' plates",
    "damaged": "Dropped, burnt or damaged in prep",
}

# Reasons that mean "we had more than we could sell" — these are the ones a
# smaller prep / order quantity can fix.
SURPLUS_REASONS = ("overproduction", "spoilage")


def co2e_kg(food_kg: float) -> float:
    return round(food_kg * CO2E_PER_KG_FOOD, 2)
