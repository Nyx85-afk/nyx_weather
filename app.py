import os
import io
import base64
from flask import Flask, render_template, abort
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

MSLP_PATH = os.path.join(os.path.dirname(__file__), 'mslp_grid.npy')
TEMP_PATH = os.path.join(os.path.dirname(__file__), 'temp_grid.npy')
METADATA_PATH = os.path.join(os.path.dirname(__file__), 'grid_metadata.npz')

def generate_chart(hour_step):
    if not os.path.exists(MSLP_PATH) or not os.path.exists(TEMP_PATH):
        return None, None, None, None, None
        
    mslp_data = np.load(MSLP_PATH)
    temp_data = np.load(TEMP_PATH)
    metadata = np.load(METADATA_PATH)
    lats = metadata["lats"]
    lons = metadata["lons"]
    
    # Check if old metadata exists without time array fallback
    times = metadata["times"] if "times" in metadata.files else [f"+{h}h" for h in range(mslp_data.shape[0])]
    
    if hour_step < 0 or hour_step >= mslp_data.shape[0]:
        return None, None, None, None, None
        
    mslp_2d = mslp_data[hour_step, :, :]
    temp_2d = temp_data[hour_step, :, :]
    
    # Format the raw timestamp string to look readable (e.g., "2026-05-28 16:00")
    raw_time = str(times[hour_step])
    formatted_time = raw_time.replace('T', ' ') + " UTC"
    
    plt.figure(figsize=(6, 6), facecolor='#121212')
    ax = plt.axes()
    ax.set_facecolor('#1a1a1a')
    
    bounds = np.linspace(10.0, 35.0, 16)
    temp_contours = ax.contourf(lons, lats, temp_2d, levels=bounds, cmap='YlOrRd', 
                                extend='both', alpha=0.5, zorder=0)
    
    cbar = plt.colorbar(temp_contours, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8, ticks=[10, 15, 20, 25, 30, 35])
    cbar.ax.tick_params(labelsize=8, colors='#e0e0e0')
    cbar.set_label('2m Temperature (°C)', color='#e0e0e0', fontfamily='monospace', fontsize=9)
    cbar.outline.set_visible(False)
    
    # Geometries
    uk_lon = [-5.0, -5.5, -4.5, -3.0, -3.5, -5.0, -6.0, -5.0, -3.5, -2.0, 1.5, 1.0, 0.5, -1.0, -2.5, -3.5, -5.0]
    uk_lat = [50.0, 52.0, 53.0, 54.5, 56.0, 56.5, 58.5, 57.5, 56.0, 55.0, 51.0, 50.5, 50.5, 50.5, 50.0, 50.2, 50.0]
    ire_lon = [-10.0, -10.0, -9.0, -7.0, -6.0, -6.0, -7.0, -8.5, -10.0]
    ire_lat = [51.5,  53.0,  54.5,  55.0,  54.0,  52.0,  51.5,  51.3,  51.5]
    fr_lon = [-5.0, -4.5, -2.0, 0.0, 1.5, 3.0, 5.0]
    fr_lat = [48.0, 48.5, 49.5, 49.5, 50.0, 51.0, 51.0]

    ax.plot(uk_lon, uk_lat, color='#222222', linewidth=2.5, linestyle='-', alpha=0.8, zorder=1)
    ax.plot(ire_lon, ire_lat, color='#222222', linewidth=2.5, linestyle='-', alpha=0.8, zorder=1)
    ax.plot(fr_lon, fr_lat, color='#222222', linewidth=2.5, linestyle='-', alpha=0.8, zorder=1)
    
    ax.plot(0.5, 51.0, marker='x', color='#ff3333', markersize=8, zorder=4)
    ax.text(1.2, 51.2, "KENT", color='#ff3333', fontfamily='monospace', fontsize=9, fontweight='bold', zorder=4)
    
    contours = ax.contour(lons, lats, mslp_2d, colors='#00ccaa', linewidths=1.2, zorder=3)
    ax.clabel(contours, inline=True, fmt='%1.0f', fontsize=10, colors='#e0e0e0')
    
    ax.set_xlim(-15.0, 15.0)
    ax.set_ylim(35.0, 65.0)
    
    ax.tick_params(colors='#e0e0e0', labelsize=10)
    for spine in ax.spines.values():
        spine.set_color('#333333')
        
    plt.title(f"SYNOPTIC MATRIX // HOUR: +{hour_step}h", color='#e0e0e0', fontfamily='monospace')
    
    img_buf = io.BytesIO()
    plt.savefig(img_buf, format='png', bbox_inches='tight', facecolor='#121212')
    img_buf.seek(0)
    plt.close()
    
    encoded_img = base64.b64encode(img_buf.getvalue()).decode('utf-8')
    
    lat_idx = (np.abs(lats - 51.0)).argmin()
    lon_idx = (np.abs(lons - 0.5)).argmin()
    local_pressure = mslp_2d[lat_idx, lon_idx]
    local_temp = temp_2d[lat_idx, lon_idx]
    
    return encoded_img, f"{local_pressure:.1f}", f"{local_temp:.1f}", mslp_data.shape[0], formatted_time

@app.route('/')
def home():
    chart_img, pressure, temp, _, timestamp = generate_chart(0)
    return render_template('index.html', chart_img=chart_img, pressure=pressure, temp=temp, current_hour=0, timestamp=timestamp)

@app.route('/hour/<int:step>')
def view_hour(step):
    chart_img, pressure, temp, total_steps, timestamp = generate_chart(step)
    if chart_img == None:
        abort(404)
    return render_template('index.html', chart_img=chart_img, pressure=pressure, temp=temp, current_hour=step, timestamp=timestamp)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
