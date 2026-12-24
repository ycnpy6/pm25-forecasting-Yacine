from pathlib import Path
B=Path(__file__).resolve().parents[1]; R=B/'results'; (R/'figures').mkdir(parents=True,exist_ok=True)
X=['temperature_celsius','pressure_mb','wind_u','wind_v','NO2','CO','O3','AOD']
