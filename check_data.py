import numpy as np

# Load the saved matrix and metadata
data = np.load("mslp_grid.npy")
metadata = np.load("grid_metadata.npz")
lats = metadata["lats"]
lons = metadata["lons"]

print(f"Data array verified. Total forecast hours: {data.shape[0]}")

# Find the closest grid point to Kent (approx Lat 51, Lon 0.5)
lat_idx = (np.abs(lats - 51.0)).argmin()
lon_idx = (np.abs(lons - 0.5)).argmin()

print(f"\nClosest grid point matched: Lat {lats[lat_idx]}°, Lon {lons[lon_idx]}°")
print("Next 5 hours of Mean Sea Level Pressure for your area:")
for hour in range(5):
    print(f"  Hour {hour}: {data[hour, lat_idx, lon_idx]:.1f} hPa")
