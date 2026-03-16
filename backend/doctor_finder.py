import math
from typing import Optional

import requests

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "HealthScan/1.0 (educational project)"}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)

    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def _geocode_city(city: str, state: str) -> tuple[Optional[float], Optional[float]]:
    if not city:
        return None, None

    query = f"{city}, {state}".strip().strip(",")
    params = {"q": query, "format": "json", "limit": 1}

    try:
        response = requests.get(NOMINATIM_URL, params=params, headers=HEADERS, timeout=12)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return None, None

    if not data:
        return None, None

    return float(data[0]["lat"]), float(data[0]["lon"])


def find_nearby_dermatologists(
    city: str = "",
    state: str = "",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    radius_km: float = 10,
) -> list[dict]:
    if latitude is None or longitude is None:
        latitude, longitude = _geocode_city(city, state)

    if latitude is None or longitude is None:
        return []

    radius_m = int(max(radius_km, 1) * 1000)
    query = f"""
    [out:json][timeout:25];
    (
      node["amenity"="doctors"](around:{radius_m},{latitude},{longitude});
      way["amenity"="doctors"](around:{radius_m},{latitude},{longitude});
      relation["amenity"="doctors"](around:{radius_m},{latitude},{longitude});
    );
    out center tags;
    """

    try:
        response = requests.post(OVERPASS_URL, data=query, headers=HEADERS, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []

    doctors = []
    for element in payload.get("elements", []):
        tags = element.get("tags", {})
        name = tags.get("name")
        if not name:
            continue

        lat = element.get("lat") or element.get("center", {}).get("lat")
        lon = element.get("lon") or element.get("center", {}).get("lon")
        if lat is None or lon is None:
            continue

        doctors.append(
            {
                "name": name,
                "specialty": tags.get("healthcare:speciality", "General/Dermatology"),
                "address": tags.get("addr:full")
                or ", ".join(
                    part
                    for part in [
                        tags.get("addr:housenumber"),
                        tags.get("addr:street"),
                        tags.get("addr:city"),
                    ]
                    if part
                ),
                "distance_km": round(_haversine_km(latitude, longitude, float(lat), float(lon)), 2),
            }
        )

    doctors.sort(key=lambda item: item["distance_km"])
    return doctors[:8]
