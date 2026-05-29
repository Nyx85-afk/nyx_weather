#!/usr/bin/env python3
import sys
import time
import requests
import numpy as np

def fetch_weather_grid():
    lat_min, lat_max = 35.0, 65.0
    lon_min, lon_max = -15.0, 15.0
    spacing = 1.0  

    lats = [round(lat_min + i * spacing, 2) for i in range(int((lat_max - lat_min) / spacing) + 1)]
    lons = [round(lon_min + j * spacing, 2) for j in range(int((lon_max - lon_min) / spacing) + 1)]

    latitude_list = [lat for lat in lats for lon in lons]
    longitude_list = [lon for lat in lats for lon in lons]

    url = "https://api.open-meteo.com/v1/forecast"
    batch_size = 40  
    response_data = []

    total_points = len(latitude_list)
    print(f"Starting secure sync for {total_points} coordinates...")
    
    for idx in range(0, total_points, batch_size):
        batch_lats = latitude_list[idx:idx + batch_size]
        batch_lons = longitude_list[idx:idx + batch_size]
        
        params = {
            "latitude": ",".join(map(str, batch_lats)),
            "longitude": ",".join(map(str, batch_lons)),
            "hourly": "pressure_msl,temperature_2m",
            "timezone": "UTC"
        }
        
        current_batch = (idx // batch_size) + 1
        total_batches = (total_points + batch_size - 1) // batch_size
        print(f" -> Downloading batch {current_batch}/{total_batches}...", end="\r")
        sys.stdout.flush()
        
        for attempt in range(3):
            try:
                response = requests.get(url, params=params, timeout=10)
                response.raise_for_status()
                batch_data = response.json()
                
                if isinstance(batch_data, list):
                    response_data.extend(batch_data)
                else:
                    response_data.append(batch_data)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"\n[!] Permanent failure on batch {current_batch}: {e}")
                    sys.exit(1)
                time.sleep(2)
            
        time.sleep(1.5)

    print("\nProcessing binary data arrays...")
    hourly_time_strings = response_data[0]["hourly"]["time"]
    num_times = len(hourly_time_strings)
    
    mslp_array = np.zeros((num_times, len(lats), len(lons)))
    temp_array = np.zeros((num_times, len(lats), len(lons)))

    for i in range(len(lats)):
        for j in range(len(lons)):
            k = i * len(lons) + j
            if k < len(response_data):
                mslp_array[:, i, j] = response_data[k]["hourly"]["pressure_msl"]
                temp_array[:, i, j] = response_data[k]["hourly"]["temperature_2m"]

    np.save("mslp_grid.npy", mslp_array)
    np.save("temp_grid.npy", temp_array)
    # Saved the time strings into the metadata file
    np.savez("grid_metadata.npz", lats=np.array(lats), lons=np.array(lons), times=np.array(hourly_time_strings))
    print(f"Success! Matrix builds completed with time definitions.")

if __name__ == "__main__":
    fetch_weather_grid()
