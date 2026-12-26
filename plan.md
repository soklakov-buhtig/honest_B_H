
# plan.md — Архитектура и план реализации Stage 0 (`honest_B_H`)

Документ фиксирует структуру файлов, программный интерфейс (API) и критерии приёмки базового каркаса **Stage 0** для 3D-солвера уравнений Максвелла—Плебаньского.

---

## 1. Границы этапа Stage 0

На данном этапе реализуется минимальный, строго верифицируемый каркас:

- **Одна декартова сетка Yee** без двухмасштабного сопряжения (`core` / `corona`).
- **Линейный максвелловский предел** ($E \ll E_\infty$) с заложенным интерфейсом обобщённой конституции Борна—Инфельда $L(F, G)$.
- **Базовый сценарий:** распространение плоской электромагнитной волны с двумя ортогональными поляризациями.
- **Строгие запреты:** никакого скалярного поля $\psi$, никаких комплексных массивов (`np.complex128`) в ядре, никаких импортов из архивных репозиториев.

---

## 2. Структура файлов и API

### 2.1. `requirements.txt`
Базовые зависимости для вычислений, тестирования и веб-интерфейса:
- `numpy`, `numba`, `scipy`
- `plotly`, `streamlit`
- `pytest`

### 2.2. `constants.py`
Единый источник физических констант в системе СИ и функций перевода масштабов (в солвере запрещены «магические числа»):

- Скорость света: $c = 299\,792\,458\ \text{м/с}$ (`C_LIGHT`)
- Электрическая постоянная: $\varepsilon_0 = 8.8541878128 \times 10^{-12}\ \text{Ф/м}$ (`EPS0`)
- Магнитная постоянная: $\mu_0 = 4\pi \times 10^{-7}\ \text{Гн/м}$ (`MU0`)
- Предел текучести среды: $E_\infty = 1.323 \times 10^{18}\ \text{В/м}$ (`E_INF`)
- Диагностические масштабы: $r_{\mathrm{vac}} = 2.8179\ \text{фм}$ (`R_VAC_FM`), $\lambda_C = 386.16\ \text{фм}$ (`LAMBDA_C_FM`)
- Конверсия координат: `fm_to_m(x_fm)` и `m_to_fm(x_m)` ($1\ \text{фм} = 10^{-15}\ \text{м}$).

### 2.3. `grid.py`
Класс `YeeGrid3D(nx, ny, nz, box_size_fm, cfl=0.5)`:

- **Массивы полей (`float64`):** явные трёхмерные массивы компонент на разнесённой сетке Yee:
  - электрическое поле: `Ex`, `Ey`, `Ez` ($\text{В/м}$);
  - магнитная индукция: `Bx`, `By`, `Bz` ($\text{Тл}$);
  - электрическое смещение: `Dx`, `Dy`, `Dz` ($\text{Кл/м}^2$);
  - напряжённость магнитного поля: `Hx`, `Hy`, `Hz` ($\text{А/м}$).
- **Шаг по времени:** вычисляется из условия Куранта:

$$\Delta t = C_{\mathrm{CFL}} \frac{\Delta x}{c}, \qquad C_{\mathrm{CFL}} \le \frac{1}{\sqrt{3}}.$$

- **Дискретные векторные операторы:** `curl_E(...)`, `curl_H(...)`, `div_B(...)`, `div_D(...)` с поддержкой периодических граничных условий и поглощающего слоя / Mur ABC 1-го порядка.

### 2.4. `constitutive.py`
Класс `BornInfeldConstitutive(eta=1.0, delta=1e-6, linear_limit=True)`:

- **Инварианты электромагнитного поля:**

$$F = E^2 - c^2 B^2, \qquad G = c\,\mathbf{E}\cdot\mathbf{B}.$$

- **Обобщённый лагранжиан Борна—Инфельда и радикал $S$:**

$$L(F, G) = \varepsilon_0 E_\infty^2 \left(1 - S\right), \qquad S = \sqrt{\max\left(1 - \frac{F}{E_\infty^2} - \eta \frac{G^2}{E_\infty^4},\ \delta\right)}.$$

- **Конститутивные соотношения (закладываются в интерфейс модулей):**

$$\mathbf{D} = \frac{\varepsilon_0}{S}\mathbf{E} + \frac{\varepsilon_0 \eta G c}{S E_\infty^2}\mathbf{B}, \qquad \mathbf{H} = \frac{\varepsilon_0 c^2}{S}\mathbf{B} - \frac{\varepsilon_0 \eta G c}{S E_\infty^2}\mathbf{E}.$$

- **Режим Stage 0 (`linear_limit=True`):** $S \to 1$, $G \to 0$, что строго сводится к линейному вакууму $\mathbf{D} = \varepsilon_0 \mathbf{E}$, $\mathbf{H} = \mathbf{B}/\mu_0$ и прямому обращению $\mathbf{E} = \mathbf{D}/\varepsilon_0$.

### 2.5. `solver.py`
- **Инициализация:** `init_plane_wave(grid, amplitude_ratio=1e-6, direction='z', polarization_angle=0.0, wavelength_cells=16)` — задаёт согласованные поля $\mathbf{E}^0$ и $\mathbf{B}^{-1/2}$ со сдвигом на полшага по времени и пространству для точного старта FDTD-схемы без паразитных волн.
- **Интегратор:** `FDTDMaxwellSolver(grid, constitutive, boundary='periodic')`:
  1. Обновление $\mathbf{B}^{n+1/2}$ из уравнения Фарадея $\partial_t \mathbf{B} = -\nabla \times \mathbf{E}^n$.
  2. Обновление $\mathbf{D}^{n+1}$ из уравнения Ампера—Максвелла $\partial_t \mathbf{D} = \nabla \times \mathbf{H}^{n+1/2}$.
  3. Обращение конституции $\mathbf{D}^{n+1} \to \mathbf{E}^{n+1}$ и пересчёт $\mathbf{H}^{n+1}$.
  4. Пакетный запуск `run(n_steps, progress_callback=None)`.

### 2.6. `diagnostics.py`
- `total_energy(grid, constitutive)` — полная электромагнитная энергия в объёме (в Дж):

$$\mathcal{E} = \int_V \left(\mathbf{E}\cdot\mathbf{D} - L\right) dV \xrightarrow{E \ll E_\infty} \int_V \frac{1}{2}\left(\varepsilon_0 E^2 + \frac{B^2}{\mu_0}\right) dV.$$

- `max_divergences(grid)` — контроль сохранения бездивергентности: $\max\lvert\nabla \cdot \mathbf{B}\rvert$ и $\max\lvert\nabla \cdot \mathbf{D}\rvert$.
- `measure_phase_velocity(...)` — измерение фазовой скорости плоской волны и сравнение со скоростью света $c$.

### 2.7. `app.py` (Streamlit)
- **Боковая панель:** размер сетки $N$, размер бокса в $\text{фм}$ (с предупреждением при недостаточном разрешении масштаба), число Куранта $C_{\mathrm{CFL}}$, число шагов, амплитуда $E/E_\infty$, угол поляризации, параметры конституции ($E_\infty$, $\delta$).
- **Управление запуском:** расчёт запускается **только по нажатию кнопки** `Run: Linear plane wave`. Результаты сохраняются в `st.session_state`; изменение параметров визуализации не перезапускает симуляцию.
- **Визуализация (Plotly):** 1D-профиль вдоль оси распространения, 2D-срез поля, 3D-изоповерхности с явным отображением шага прореживания (`stride`) для сеток $> 48^3$, панель метрик ($v/c$, $\max\lvert\nabla\cdot\mathbf{B}\rvert$, $\max\lvert\nabla\cdot\mathbf{D}\rvert$, относительный дрейф энергии $\Delta \mathcal{E}/\mathcal{E}_0$).

### 2.8. `tests/test_stage0.py`
Набор автоматических тестов `pytest`:
1. `test_no_forbidden_constructs` — проверка отсутствия `psi`, `complex128` и старых импортов в коде ядра.
2. `test_plane_wave_speed_and_energy` — проверка скорости распространения волны $v \approx c$ (в пределах аналитической сеточной дисперсии Yee) и сохранения энергии.
3. `test_divergences_preserved` — проверка малости $\max\lvert\nabla\cdot\mathbf{B}\rvert$ и $\max\lvert\nabla\cdot\mathbf{D}\rvert$ на протяжении всей эволюции.
4. `test_orthogonal_polarizations_identical` — идентичность скорости и амплитуды для двух ортогональных поляризаций ($0^\circ$ и $90^\circ$).

---

## 3. Критерии приёмки Stage 0

- Все модули ядра, `app.py` и `tests/test_stage0.py` созданы и проходят `pytest` без ошибок.
- Плоская волна распространяется со скоростью $c$ в пределах сеточной дисперсии FDTD второго порядка.
- Величины $\max\lvert\nabla\cdot\mathbf{B}\rvert$ и $\max\lvert\nabla\cdot\mathbf{D}\rvert$ остаются на уровне машинной точности при периодических граничных условиях.
- Две ортогональные линейные поляризации эволюционируют с одинаковой скоростью и амплитудой.
- Веб-интерфейс Streamlit запускается, корректно отрисовывает поля и не запускает пересчёт при переключении графиков.
