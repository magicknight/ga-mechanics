import numpy as np

e = 0.6
E = np.linspace(0, 2 * np.pi, 501)
s, c = np.sin(E), np.cos(E)
b = np.sqrt(1 - e**2)
vx = -s / (1 - e * c)
vy = b * c / (1 - e * c)
radius = np.hypot(vx, vy - e / b)
speed = np.hypot(vx, vy)
assert np.allclose(radius, 1 / b, rtol=0, atol=1e-12)
print(speed.max(), speed.min(), radius.mean())
