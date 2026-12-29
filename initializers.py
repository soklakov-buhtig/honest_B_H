"""
Генераторы начальных электромагнитных конфигураций на сетке Yee:
- плоская волна (init_plane_wave);
- плоский гауссов цуг (init_plane_pulse);
- дискретно-бездивергентный 3D-гауссов волновой пакет (init_gaussian_packet);
- стоячая волна (init_standing_wave);
- локализованный 3D тороидально-полоидальный узел (init_toroidal_vortex).
"""

from __future__ import annotations

import numpy as np

from constants import C_LIGHT, E_INF, EPS0, fm_to_m
from constitutive import BornInfeldConstitutive
from grid import YeeGrid3D

