

import math, random, sys, argparse, time
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

DEFAULT = dict(
    seed         = 42,
    n_customers  = 20,      # tổng số khách hàng (chia cho các xe)
    n_stations   = 10,      # số trạm sạc
    n_vehicles   = 3,       # số xe điện (có thể tăng qua CLI)

    # ── Tham số vật lý xe (Table 1, bài báo) ──────────────────────────────
    battery_kwh  = 28.2,    # Pin 282 kWh → dùng 28.2 kWh (scale 1/10 cho demo)
    mass_kg      = 9000,    # Khối lượng xe [kg]
    speed_kmh    = 30.0,    # Tốc độ trung bình đô thị [km/h]
    soc_min      = 20.0,    # SOC tối thiểu (%) — giới hạn an toàn
    soc_max      = 80.0,    # SOC tối đa (%) — tránh quá sạc
    drag_scx     = 4.9,     # SCx (m² × Cd) — hệ số cản khí
    cr            = 0.012,   # Hệ số cản lăn
    eff_pwt       = 0.90,    # Hiệu suất drivetrain ηPWT
    rho_air       = 1.225,   # Mật độ không khí [kg/m³]
    g_acc         = 9.81,    # Gia tốc trọng trường [m/s²]

    # ── Tham số ACS (Section 4.1.2, bài báo) ──────────────────────────────
    n_ants       = 30,      # Số kiến mỗi xe (bài báo: = số nodes)
    n_iter       = 80,      # Số vòng lặp (bài báo: hội tụ 40-60 iter)
    rho          = 0.5,     # Tốc độ bay hơi pheromone (bài báo: ρ=0.5)
    phi          = 0.1,     # Hệ số cập nhật cục bộ φ (bài báo: ACS local)
    alpha        = 1.0,     # Trọng số pheromone α (bài báo: α=β=γ=1)
    beta         = 1.0,     # Trọng số heuristic β
    gamma        = 1.0,     # Trọng số năng lượng γ
    k_sigmoid    = 1.0,     # Độ dốc sigmoid k (bài báo: k=1)

    capacity     = 200.0,   # Tải trọng tối đa mỗi xe [kg]
    area         = 12.0,    # Kích thước bản đồ [km × km]
    anim_delay   = 55,      # Tốc độ animation [ms/frame]
)

# Bảng màu xe — tối đa 8 xe
VEHICLE_COLORS = [
    '#58a6ff',  
    '#3fb950', 
    '#f0883e',  
    '#d2a8ff', 
    '#ffa657',  
    '#ff7b72',  
    '#56d364',  
    '#79c0ff', 
]
N_MAX_VEHICLES = 8

# ══════════════════════════════════════════════════════════════════════════════
#  CẤU TRÚC DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════════════
class Customer:
    def __init__(self, id, x, y, tw_s, tw_e, svc, dem):
        self.id = id; self.x = x; self.y = y
        self.tw_start = tw_s; self.tw_end = tw_e
        self.service_time = svc; self.demand = dem

class Station:
    def __init__(self, id, x, y, kw, stype):
        self.id = id; self.x = x; self.y = y
        self.power_kw = kw; self.station_type = stype

class EV:
    """
    Mô hình tiêu thụ năng lượng vật lý (Eq.1-3, bài báo Donval 2026)
    Pwheels = v × (M×g×Cr + ½×ρ_air×v²×SCx)
    E = Pwheels × Δt × ηPWT
    """
    def __init__(self, d):
        self.bat   = d['battery_kwh']
        self.mass  = d['mass_kg']
        self.spd   = d['speed_kmh']
        self.smin  = d['soc_min']
        self.smax  = d['soc_max']
        self.cap   = d['capacity']
        self.drag  = d['drag_scx']
        self.cr    = d['cr']
        self.eff   = d['eff_pwt']
        self.rho_a = d['rho_air']
        self.g     = d['g_acc']

        v = self.spd / 3.6  # [m/s]
        # Công suất bánh xe theo vật lý: F_rolling + F_aero (bỏ qua dốc cho demo)
        self._P = v * (self.mass * self.g * self.cr
                       + 0.5 * self.rho_a * v**2 * self.drag)
        self._v = v

    def kwh(self, dist_km):
        """Năng lượng tiêu thụ [kWh] cho đoạn đường dist_km [km]"""
        if dist_km <= 0: return 0.0
        dt = dist_km * 1000 / self._v   # thời gian [s]
        return max(self._P * dt * self.eff / 3_600_000, 0.0)

    def kwh_arr(self, dist_arr):
        """Vectorized version của kwh()"""
        dt = np.where(dist_arr > 0, dist_arr * 1000 / self._v, 0.0)
        return np.maximum(self._P * dt * self.eff / 3_600_000, 0.0)

    def charge_min(self, soc_now, power_kw):
        """Thời gian sạc [phút] để đạt SOC_max từ soc_now%"""
        needed = (self.smax - soc_now) / 100 * self.bat   # [kWh]
        return max(needed / power_kw * 60, 0.0) if power_kw > 0 else 0.0

    def range_km(self, soc_pct):
        """Phạm vi ước tính [km] với SOC = soc_pct%"""
        e_avail = (soc_pct - self.smin) / 100 * self.bat  # [kWh]
        if self._P <= 0: return 0.0
        return e_avail * 3_600_000 / (self._P * self.eff) / 1000


# ══════════════════════════════════════════════════════════════════════════════
#  SINH DỮ LIỆU GIẢ LẬP (tương tự Paris last-mile scenario)
# ══════════════════════════════════════════════════════════════════════════════
def gen_data(d):
    random.seed(d['seed']); np.random.seed(d['seed'])
    area  = d['area']
    depot = (area / 2, area / 2)

    # Khách hàng — phân bố ngẫu nhiên, thời gian giao hàng có cửa sổ
    custs = []
    for i in range(d['n_customers']):
        x  = random.uniform(.5, area - .5)
        y  = random.uniform(.5, area - .5)
        tw_s = random.uniform(60, 480)     # mở cửa 1h–8h (phút từ 0h)
        tw_e = tw_s + random.uniform(30, 90)
        svc  = random.uniform(5, 15)       # thời gian phục vụ [phút]
        dem  = random.uniform(10, 50)      # trọng lượng hàng [kg]
        custs.append(Customer(i+1, x, y, tw_s, tw_e, svc, dem))
    custs.sort(key=lambda c: c.tw_start)
    for i, c in enumerate(custs): c.id = i + 1

    # Trạm sạc — 3 loại theo bài báo: slow 7.4kW, medium 22kW, fast 50kW
    stas = []
    for i in range(d['n_stations']):
        x   = random.uniform(.5, area - .5)
        y   = random.uniform(.5, area - .5)
        pw  = random.choice([7.4, 22.0, 50.0])
        sty = 'slow' if pw <= 7.4 else ('medium' if pw <= 22 else 'fast')
        stas.append(Station(i+1, x, y, pw, sty))

    return depot, custs, stas


# ══════════════════════════════════════════════════════════════════════════════
#  PHÂN CÔNG KHÁCH HÀNG — k-means + cân bằng tải
# ══════════════════════════════════════════════════════════════════════════════
def assign_customers(depot, custs, n_vehicles, capacity, seed=42):
    """
    Gom cụm khách hàng theo vị trí địa lý (k-means đơn giản),
    sau đó cân bằng tải trọng giữa các xe.
    """
    random.seed(seed + 100)
    area = 12.0
    # Khởi tạo tâm ngẫu nhiên
    centers = [(random.uniform(1, area-1), random.uniform(1, area-1))
               for _ in range(n_vehicles)]
    groups  = [[] for _ in range(n_vehicles)]

    for _ in range(30):  # k-means iterations
        groups = [[] for _ in range(n_vehicles)]
        for c in custs:
            dists = [math.hypot(c.x - cx, c.y - cy) for cx, cy in centers]
            groups[int(np.argmin(dists))].append(c)
        for k in range(n_vehicles):
            if groups[k]:
                centers[k] = (
                    sum(c.x for c in groups[k]) / len(groups[k]),
                    sum(c.y for c in groups[k]) / len(groups[k]),
                )

    # Cân bằng tải: chuyển khách từ xe quá tải sang xe còn chỗ
    for _ in range(100):
        changed = False
        for k in range(n_vehicles):
            load = sum(c.demand for c in groups[k])
            if load > capacity and len(groups[k]) > 1:
                cx, cy   = centers[k]
                farthest = max(groups[k],
                               key=lambda c: math.hypot(c.x-cx, c.y-cy))
                for k2 in range(n_vehicles):
                    if k2 != k:
                        load2 = sum(c.demand for c in groups[k2])
                        if load2 + farthest.demand <= capacity:
                            groups[k].remove(farthest)
                            groups[k2].append(farthest)
                            changed = True
                            break
        if not changed:
            break

    # Đảm bảo không xe nào trống
    for k in range(n_vehicles):
        if not groups[k]:
            biggest = max(range(n_vehicles), key=lambda i: len(groups[i]))
            if len(groups[biggest]) > 1:
                groups[k].append(groups[biggest].pop())

    return groups


# ══════════════════════════════════════════════════════════════════════════════
#  PHEROMONE ĐỘNG — Eq.9, bài báo Donval 2026
# ══════════════════════════════════════════════════════════════════════════════
def f_soc(soc_pct):
    """
    f(x): SOC-awareness (Eq. bài báo)
    = 0.001 nếu SOC ≥ 80% (đủ pin, không cần sạc)
    = 10/x³  nếu SOC < 80% (càng ít pin càng cần sạc gấp)
    """
    if soc_pct >= 80:
        return 0.001
    return min(10.0 / max(soc_pct**3, 1e-9), 200.0)

def g_dist(dist_to_sta):
    """g(y) = 1/y — trạm càng gần càng hấp dẫn"""
    return 1.0 / max(dist_to_sta, 0.01)

def h_time(time_ratio, power_kw):
    """
    h(x, L, n): time margin function (Eq. bài báo)
    - time_ratio ∈ [0,1]: 0=còn nhiều thời gian, 1=gần hết
    - Ưu tiên trạm chậm khi còn thời gian, trạm nhanh khi gấp
    """
    L_norm = (power_kw - 3.8) / (300 - 3.8)
    if time_ratio <= 0.33:
        return L_norm
    elif time_ratio > 0.66:
        return 1 - L_norm
    else:
        return max(0.5 - L_norm, 0)

def dynamic_pheromone(soc, dist_sta, time_ratio, power_kw):
    """
    pheromone = 3 × f(SOC) × g(dist) × h(time)   [Eq.9]
    Giá trị cao → cạnh này hấp dẫn để ghé sạc
    """
    return 3.0 * f_soc(soc) * g_dist(dist_sta) * h_time(time_ratio, power_kw)


# ══════════════════════════════════════════════════════════════════════════════
#  ACS ĐƠN XE — Section 3.4, bài báo Donval 2026
# ══════════════════════════════════════════════════════════════════════════════
class SingleVehicleACS:
    """
    Ant Colony System cho một xe điện.
    Tích hợp:
      - Cập nhật pheromone động (Eq.9)
      - Quy tắc lựa chọn cạnh năng lượng (Eq.10)
      - Hàm sigmoid để chuyển đổi client/trạm sạc (Section 3.4.2)
      - Cập nhật pheromone cục bộ (Eq.6) và toàn cục (Eq.7)
    """
    def __init__(self, vehicle_id, depot, custs, stas, ev, d):
        self.vid   = vehicle_id
        self.depot = depot
        self.C     = custs          # danh sách Customer
        self.S     = stas           # danh sách Station
        self.ev    = ev
        self.nc    = len(custs)
        self.ns    = len(stas)
        self.nn    = 1 + self.nc + self.ns   # depot + KH + trạm

        self.na    = d['n_ants']
        self.ni    = d['n_iter']
        self.rho   = d['rho']
        self.phi   = d['phi']
        self.alpha = d.get('alpha', 1.0)
        self.beta  = d.get('beta',  1.0)
        self.gamma = d.get('gamma', 1.0)
        self.k_sig = d.get('k_sigmoid', 1.0)

        self._build_coords()
        self._build_D()
        self._build_eta()
        self._build_kwh()

        # Khởi tạo pheromone τ₀ = 1 / (n × L_avg)
        avg_dist  = float(np.mean(self.D[self.D > 0])) if np.any(self.D > 0) else 1.0
        self.tau0 = 1.0 / (self.nn * max(avg_dist, 1e-6))
        self.tau  = np.full((self.nn, self.nn), self.tau0)

        self.best    = None
        self.history = []   # lưu lịch sử hội tụ

    # ── Xây dựng ma trận ──────────────────────────────────────────────────
    def _build_coords(self):
        xs = [self.depot[0]] + [c.x for c in self.C] + [s.x for s in self.S]
        ys = [self.depot[1]] + [c.y for c in self.C] + [s.y for s in self.S]
        self.Xs = np.array(xs); self.Ys = np.array(ys)

    def coord(self, n):
        return (float(self.Xs[n]), float(self.Ys[n]))

    def _build_D(self):
        dx = self.Xs[:, None] - self.Xs[None, :]
        dy = self.Ys[:, None] - self.Ys[None, :]
        self.D = np.sqrt(dx**2 + dy**2)

    def _build_eta(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            self.eta = np.where(self.D > 0, 1.0 / self.D, 0.0)

    def _build_kwh(self):
        self.KWH = self.ev.kwh_arr(self.D)

    def is_sta(self, n): return n > self.nc
    def is_cus(self, n): return 0 < n <= self.nc

    # ── Sigmoid năng lượng (Eq.10, Section 3.4.2) ─────────────────────────
    def _sigmoid_energy(self, e_rest_kwh, is_station):
        """
        Eij = sigmoid(k × (Erest - Ethreshold))
        is_station=True  → ưu tiên khi pin thấp
        is_station=False → ưu tiên khi pin đủ
        """
        e_thr = self.ev.bat * self.ev.smin / 100
        exponent = self.k_sig * (e_rest_kwh - e_thr)
        exponent = max(-500, min(500, exponent))
        s = 1.0 / (1.0 + math.exp(-exponent))
        return (1 - s) if is_station else s

    # ── Chọn trạm sạc tốt nhất ────────────────────────────────────────────
    def _pick_station(self, cur, soc_pct, time_now, next_cust):
        if self.ns == 0: return None
        sta_ids = np.arange(self.nc + 1, self.nn)
        ds      = self.D[cur, sta_ids]
        pws     = np.array([s.power_kw for s in self.S])

        # Tỉ lệ thời gian còn lại đến cửa sổ giao hàng
        t_ratio = float(np.clip(
            1.0 - (next_cust.tw_end - time_now) / max(next_cust.tw_end, 1.0),
            0.0, 1.0
        ))

        # Dynamic pheromone cho mỗi trạm
        dp = np.array([
            dynamic_pheromone(soc_pct, float(ds[i]), t_ratio, float(pws[i]))
            for i in range(self.ns)
        ])

        # Energy factor (sigmoid)
        e_rest = soc_pct / 100 * self.ev.bat
        ef     = self._sigmoid_energy(e_rest, True)

        # Xác suất chọn trạm (Eq.10)
        scores = (self.tau[cur, sta_ids]**self.alpha
                  * self.eta[cur, sta_ids]**self.beta
                  * (dp + 1e-9)**self.gamma
                  * ef)
        tot = scores.sum()
        if tot <= 0:
            return int(np.random.randint(self.ns))
        return int(np.random.choice(self.ns, p=scores / tot))

    # ── Xây lộ trình cho 1 kiến ───────────────────────────────────────────
    def _build_route(self):
        route  = [0]      # bắt đầu từ depot
        soc    = 100.0    # SOC ban đầu 100%
        t      = 0.0      # thời gian [phút]
        viol   = 0        # số vi phạm cửa sổ thời gian
        cur    = 0        # node hiện tại
        soc_h  = [100.0]  # lịch sử SOC
        t_h    = [0.0]    # lịch sử thời gian
        events = []       # sự kiện pin/vi phạm

        total_dem = 0.0

        for ci in range(self.nc):
            nid = ci + 1
            cus = self.C[ci]

            # Kiểm tra có đủ pin đến KH không
            need_pct = self.KWH[cur, nid] / self.ev.bat * 100
            if soc - need_pct < self.ev.smin:
                # Cần ghé trạm sạc
                si = self._pick_station(cur, soc, t, cus)
                if si is not None:
                    sn  = si + self.nc + 1
                    sta = self.S[si]
                    # Đi đến trạm
                    soc -= self.KWH[cur, sn] / self.ev.bat * 100
                    t   += self.D[cur, sn] / self.ev.spd * 60
                    if soc < self.ev.smin:
                        events.append(dict(
                            node=sn, soc=round(soc, 1), t=round(t, 1),
                            msg=(f'⚠ Pin {soc:.1f}% < {self.ev.smin}% '
                                 f'tại Trạm-{sta.id} ({sta.power_kw:.0f}kW)')
                        ))
                    # Sạc đến SOC_max
                    charge_time = self.ev.charge_min(soc, sta.power_kw)
                    t  += charge_time
                    soc = self.ev.smax
                    route.append(sn)
                    cur = sn
                    soc_h.append(soc); t_h.append(t)
                    events.append(dict(
                        node=sn, soc=round(soc, 1), t=round(t, 1),
                        msg=(f'⚡ Sạc tại Trạm-{sta.id} ({sta.station_type}) '
                             f'{sta.power_kw:.0f}kW, mất {charge_time:.1f}ph')
                    ))

            # Di chuyển đến khách hàng
            soc = max(soc - self.KWH[cur, nid] / self.ev.bat * 100, 0.0)
            t  += self.D[cur, nid] / self.ev.spd * 60

            # Kiểm tra cửa sổ thời gian
            if t < cus.tw_start:
                t = cus.tw_start  # chờ nếu đến sớm
            if t > cus.tw_end:
                viol += 1
                events.append(dict(
                    node=nid, soc=round(soc, 1), t=round(t, 1),
                    msg=(f'❌ KH-{cus.id}: đến {t:.0f}ph, '
                         f'cửa sổ {cus.tw_start:.0f}–{cus.tw_end:.0f}ph '
                         f'(trễ {t-cus.tw_end:.0f}ph)')
                ))

            t         += cus.service_time
            total_dem += cus.demand
            route.append(nid)
            cur = nid
            soc_h.append(soc); t_h.append(t)

        # Về depot
        soc = max(soc - self.KWH[cur, 0] / self.ev.bat * 100, 0.0)
        t  += self.D[cur, 0] / self.ev.spd * 60
        route.append(0)
        soc_h.append(soc); t_h.append(t)

        dist = float(sum(self.D[route[i], route[i+1]]
                         for i in range(len(route) - 1)))
        ncha = sum(1 for n in route if self.is_sta(n))

        return dict(
            route=route, soc_h=soc_h, t_h=t_h,
            viol=viol, dist=dist, time=t,
            total_dem=total_dem, ncha=ncha,
            battery_events=events,
        )

    # ── Cập nhật pheromone toàn cục (Eq.7) ───────────────────────────────
    def _global_update(self, route, cost):
        delta = 1.0 / max(cost, 1e-6)
        for i in range(len(route) - 1):
            a, b = route[i], route[i+1]
            self.tau[a, b] = (1 - self.rho) * self.tau[a, b] + self.rho * delta
            self.tau[b, a] = self.tau[a, b]

    # ── Chạy ACS ──────────────────────────────────────────────────────────
    def run(self):
        best_viol = float('inf')
        best_cost = float('inf')

        for it in range(self.ni):
            solutions = []
            for _ in range(self.na):
                res  = self._build_route()
                cost = res['dist'] + res['viol'] * 10.0

                # Cập nhật pheromone cục bộ (Eq.6) cho lộ trình feasible
                if res['viol'] == 0:
                    r = res['route']
                    for i in range(len(r) - 1):
                        a, b = r[i], r[i+1]
                        self.tau[a, b] = ((1-self.phi)*self.tau[a, b]
                                          + self.phi * self.tau0)
                        self.tau[b, a] = self.tau[a, b]
                solutions.append((cost, res))

            # Sắp xếp theo (vi phạm, chi phí)
            solutions.sort(key=lambda x: (x[1]['viol'], x[0]))
            bc2, br = solutions[0]

            if (br['viol'] < best_viol or
                    (br['viol'] == best_viol and bc2 < best_cost)):
                best_viol = br['viol']
                best_cost = bc2
                self.best = br

            # Cập nhật pheromone toàn cục với lộ trình tốt nhất
            self._global_update(self.best['route'], best_cost)
            self.history.append(dict(it=it, cost=best_cost, viol=best_viol))

        return self.best


# ══════════════════════════════════════════════════════════════════════════════
#  IN KẾT QUẢ TERMINAL — GIẢI THÍCH CHI TIẾT
# ══════════════════════════════════════════════════════════════════════════════
def print_header():
    print()
    print("╔" + "═"*74 + "╗")
    print("║" + " "*15 + "🚗 ACS MULTI-VEHICLE EV ROUTING" + " "*28 + "║")
    print("║" + " "*5 + "Donval et al., Sustainability 2026, 18, 417" + " "*26 + "║")
    print("╚" + "═"*74 + "╝")
    print()

def print_params(d, ev):
    print("━"*60)
    print("  📋 THAM SỐ BÀI TOÁN")
    print("━"*60)
    print(f"  Số xe (EV)       : {d['n_vehicles']}")
    print(f"  Khách hàng       : {d['n_customers']}")
    print(f"  Trạm sạc         : {d['n_stations']}")
    print()
    print("  ── Mô hình xe điện (Table 1, bài báo) ──")
    print(f"  Pin               : {d['battery_kwh']} kWh")
    print(f"  Khối lượng        : {d['mass_kg']} kg")
    print(f"  Tốc độ TBình      : {d['speed_kmh']} km/h")
    print(f"  SOC tối thiểu     : {d['soc_min']}%  (ngưỡng an toàn)")
    print(f"  SOC tối đa        : {d['soc_max']}%  (tránh quá sạc)")
    print(f"  Hiệu suất ηPWT    : {d['eff_pwt']}")
    print(f"  Hệ số cản lăn Cr  : {d['cr']}")
    print(f"  SCx (aero)        : {d['drag_scx']} m²")
    print(f"  Phạm vi ở 100%    : {ev.range_km(100):.1f} km")
    print(f"  Phạm vi ở SOC_min : {ev.range_km(d['soc_min']):.1f} km (= 0)")
    print()
    print("  ── Tham số ACS (Section 4.1.2, bài báo) ──")
    print(f"  Số kiến / vòng    : {d['n_ants']}")
    print(f"  Số vòng lặp       : {d['n_iter']}")
    print(f"  Bay hơi ρ         : {d['rho']}  (Eq.4: τ←(1-ρ)τ + ρΔτ)")
    print(f"  Cập nhật cục bộ φ : {d['phi']}  (Eq.6: τ←(1-φ)τ + φτ₀)")
    print(f"  α, β, γ           : {d['alpha']}, {d['beta']}, {d['gamma']}  (Eq.10)")
    print(f"  k_sigmoid         : {d['k_sigmoid']}  (Eq. sigmoid năng lượng)")
    print()

def print_assignment(groups, d):
    print("━"*60)
    print("  📦 PHÂN CÔNG KHÁCH HÀNG (k-means + cân bằng tải)")
    print("━"*60)
    print(f"  {'Xe':<10} {'Số KH':>6} {'Tải (kg)':>10} {'% Capacity':>12}")
    print("  " + "─"*42)
    for vi, g in enumerate(groups):
        if not g: continue
        load = sum(c.demand for c in g)
        pct  = load / d['capacity'] * 100
        bar  = '▓' * int(pct / 10) + '░' * (10 - int(pct / 10))
        print(f"  Xe-{vi+1:<7} {len(g):>6} {load:>10.1f} {bar} {pct:>5.1f}%")
    print()

def print_vehicle_result(vi, vd, ev, d):
    r   = vd['result']
    acs = vd['acs_obj']
    col_label = vd['label']
    nc        = len(vd['customers'])
    load      = r['total_dem']

    print(f"  {'─'*56}")
    print(f"  🚗 {col_label}  ({nc} khách hàng, tải {load:.1f}/{d['capacity']:.0f} kg)")
    print(f"  {'─'*56}")

    # Lộ trình
    route_str = []
    for n in r['route']:
        if n == 0:
            route_str.append('🏭')
        elif acs.is_cus(n):
            route_str.append(f'KH{n}')
        else:
            si = n - 1 - acs.nc
            sta = vd['acs_obj'].S[si]
            route_str.append(f'⚡T{sta.id}({sta.power_kw:.0f}kW)')
    print(f"  Lộ trình : {' → '.join(route_str)}")
    print()

    # Chỉ số hiệu suất
    print(f"  Khoảng cách     : {r['dist']:.2f} km")
    print(f"  Thời gian       : {r['time']:.0f} phút  ({r['time']/60:.1f} giờ)")
    print(f"  Số lần sạc      : {r['ncha']} lần")
    print(f"  Vi phạm TW      : {r['viol']} lần", end='')
    if r['viol'] == 0:
        print("  ✅ Hoàn toàn hợp lệ!")
    else:
        print(f"  ❌ ({r['viol']} cửa sổ thời gian bị vi phạm)")

    # SOC cuối
    soc_end = r['soc_h'][-1]
    bar = '█' * int(soc_end/10) + '░' * (10 - int(soc_end/10))
    print(f"  SOC khi về      : [{bar}] {soc_end:.1f}%")

    # EV feasibility theo bài báo
    feasible_range = r['dist'] < 90.0   # bài báo: < 90km thường khả thi
    print(f"  EV-feasible     : {'✅ Có (<90km)' if feasible_range else '⚠ Cần kiểm tra (>90km)'}")

    # Sự kiện pin & vi phạm
    if r['battery_events']:
        print()
        print("  📋 Nhật ký sự kiện:")
        for ev_item in r['battery_events'][:6]:   # hiện tối đa 6
            print(f"     t={ev_item['t']:.0f}ph  SOC={ev_item['soc']:.0f}%  {ev_item['msg']}")
        if len(r['battery_events']) > 6:
            print(f"     ... và {len(r['battery_events'])-6} sự kiện khác")
    print()

def print_comparison(vehicles_data, ev, d):
    print()
    print("╔" + "═"*74 + "╗")
    print("║" + " "*20 + "📊 BẢNG SO SÁNH KẾT QUẢ" + " "*30 + "║")
    print("╚" + "═"*74 + "╝")
    print()
    print(f"  {'Xe':<10} {'KH':>4} {'Km':>7} {'Giờ':>6} "
          f"{'Sạc':>5} {'TW-vi phạm':>12} {'Tải%':>6} {'Khả thi':>10}")
    print("  " + "─"*68)

    scores = []
    for vd in vehicles_data:
        r    = vd['result']
        nc   = len(vd['customers'])
        dm   = r['total_dem']
        load_pct = dm / d['capacity'] * 100
        feas = '✅ Có' if r['dist'] < 90 and r['viol'] == 0 else \
               ('⚠ Cận' if r['dist'] < 90 else '❌ Rủi ro')
        print(f"  {vd['label']:<10} {nc:>4} {r['dist']:>7.2f} "
              f"{r['time']/60:>6.1f} {r['ncha']:>5} "
              f"{r['viol']:>12} {load_pct:>6.0f}% {feas:>10}")
        scores.append(r['dist'] + r['viol']*10 + r['ncha']*0.5)

    total_d  = sum(vd['result']['dist'] for vd in vehicles_data)
    total_v  = sum(vd['result']['viol'] for vd in vehicles_data)
    total_c  = sum(vd['result']['ncha'] for vd in vehicles_data)
    total_nc = sum(len(vd['customers'])  for vd in vehicles_data)
    print("  " + "─"*68)
    print(f"  {'TỔNG':<10} {total_nc:>4} {total_d:>7.2f} "
          f"{'':>6} {total_c:>5} {total_v:>12}")
    print()

    # Xe tốt nhất
    best_idx = int(np.argmin(scores))
    print(f"  🏆 Xe hiệu quả nhất: {vehicles_data[best_idx]['label']}")
    print(f"     Score tổng hợp (dist + viol×10 + sạc×0.5) = "
          f"{scores[best_idx]:.2f}")
    print()

    # Phân tích theo bài báo
    print("─"*74)
    print("  📖 PHÂN TÍCH THEO BÀI BÁO DONVAL 2026")
    print("─"*74)
    print()
    avg_dist = total_d / len(vehicles_data) if vehicles_data else 0
    print(f"  ① Quãng đường TB mỗi xe: {avg_dist:.1f} km")
    if avg_dist < 90:
        print(f"     → Dưới 90 km: EV có thể thực hiện khả thi (phù hợp bài báo)")
    else:
        print(f"     → Trên 90 km: Cần nhiều lần sạc, nguy cơ trễ TW cao hơn")

    total_charge = total_c
    print()
    print(f"  ② Tổng số lần sạc: {total_charge} lần "
          f"(TB {total_charge/len(vehicles_data):.1f} lần/xe)")
    print(f"     → Bài báo: trung bình 2-4 lần sạc/xe cho tuyến <90km")
    avg_charge = total_charge / len(vehicles_data) if vehicles_data else 0
    if avg_charge <= 4:
        print(f"     → Kết quả nằm trong phạm vi kỳ vọng ✅")
    else:
        print(f"     → Số lần sạc cao, cần xem xét lại phân công khách hàng")

    print()
    print(f"  ③ Vi phạm cửa sổ thời gian: {total_v} tổng")
    if total_v == 0:
        print(f"     → Không vi phạm TW: lộ trình hoàn toàn khả thi ✅")
    else:
        print(f"     → Có {total_v} vi phạm: mỗi lần sạc trễ ~7-12 phút (bài báo)")
        print(f"     → Nguyên nhân: tích lũy delay từ các lần sạc giữa tuyến")

    print()
    print(f"  ④ Thời gian hội tụ ACS:")
    for vd in vehicles_data:
        hist = vd['acs_obj'].history
        # Tìm iteration hội tụ (cost không đổi 10 iter liên tiếp)
        converge_it = len(hist)
        for i in range(10, len(hist)):
            window = [h['cost'] for h in hist[i-10:i]]
            if max(window) - min(window) < 0.01:
                converge_it = i - 10; break
        print(f"     {vd['label']}: hội tụ tại vòng ~{converge_it}/{d['n_iter']} "
              f"(bài báo: 40-60 iter)")

    print()
    print("  ⑤ Giải thích màn hình animation:")
    print("     • Xe di chuyển theo màu riêng; trail = đường đã đi")
    print("     • Màu xe đổi: XANH (pin >50%) → VÀNG (20-50%) → ĐỎ (<20%)")
    print("     • ⚡ Tam giác = trạm sạc; màu tươi=nhanh, vàng=TB, cam=chậm")
    print("     • Cột 'SOC' theo dõi pin theo thời gian thực mỗi xe")
    print("     • Biểu đồ 'Hội tụ' so sánh tốc độ cải thiện ACS các xe")
    print("     • Biểu đồ 'So sánh' thanh ngang: km / TW-viol / lần sạc")
    print("     • SPACE=dừng  R=lại đầu  +/-=tốc  Q=thoát")
    print()
    print("═"*74)
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  ANIMATION MULTI-VEHICLE
# ══════════════════════════════════════════════════════════════════════════════
def build_path(route, coord_fn, steps=50):
    path_x, path_y, seg_info = [], [], []
    for i in range(len(route) - 1):
        x0, y0 = coord_fn(route[i])
        x1, y1 = coord_fn(route[i+1])
        tt = np.linspace(0, 1, steps, endpoint=False)
        t2 = tt*tt*(3 - 2*tt)      # smooth Hermite interpolation
        path_x.extend((x0 + (x1-x0)*t2).tolist())
        path_y.extend((y0 + (y1-y0)*t2).tolist())
        seg_info.append((len(path_x)-steps, len(path_x)-1, route[i+1]))
    path_x.append(coord_fn(route[-1])[0])
    path_y.append(coord_fn(route[-1])[1])
    return path_x, path_y, seg_info


def run_animation(depot, custs, stas, vehicles_data, d):
    BG='#0d1117'; PAN='#161b22'; TX='#e6edf3'
    RED='#f85149'; YEL='#d29922'; GRN='#3fb950'
    STEPS = 50
    nv    = len(vehicles_data)

    # ── Precompute đường dẫn & nội suy SOC ──
    for vd in vehicles_data:
        r   = vd['result']
        acs = vd['acs_obj']
        px, py, si_list = build_path(r['route'], acs.coord, STEPS)
        vd['path_x'] = px; vd['path_y'] = py; vd['seg_info'] = si_list

        fsoc, ft, fni = [], [], []
        soc_h = r['soc_h']; t_h = r['t_h']
        for seg_i, (f0, f1, nid) in enumerate(si_list):
            s0 = soc_h[min(seg_i,   len(soc_h)-1)]
            s1 = soc_h[min(seg_i+1, len(soc_h)-1)]
            t0 = t_h  [min(seg_i,   len(t_h)-1)]
            t1 = t_h  [min(seg_i+1, len(t_h)-1)]
            fsoc.extend(np.linspace(s0, s1, STEPS).tolist())
            ft  .extend(np.linspace(t0, t1, STEPS).tolist())
            fni .extend([seg_i] * STEPS)
        fsoc.append(soc_h[-1]); ft.append(t_h[-1])
        fni.append(max(0, len(r['route'])-2))
        vd['frame_soc']    = fsoc
        vd['frame_t']      = ft
        vd['frame_ni']     = fni
        vd['total_frames'] = len(px)
        vd['frame_ptr']    = 0
        vd['trail_xs']     = []
        vd['trail_ys']     = []
        vd['_soc_xs']      = []
        vd['_soc_ys']      = []

        # TW violation map
        tw_viol = {}
        for n in r['route']:
            if acs.is_cus(n):
                c   = vd['customers'][n-1]
                idx = next((i for i, nd in enumerate(r['route']) if nd == n), 0)
                ti  = t_h[min(idx, len(t_h)-1)]
                tw_viol[n] = (ti > c.tw_end)
        vd['tw_viol'] = tw_viol

    max_frames = max(vd['total_frames'] for vd in vehicles_data)

    # ── Layout: map + SOC panels + convergence + comparison ──
    nrows = max(nv, 3)
    fig   = plt.figure(figsize=(20, 11), facecolor=BG)
    fig.canvas.manager.set_window_title(
        'ACS Multi-Vehicle EV Routing — Donval et al. 2026')

    gs = GridSpec(nrows, 3, figure=fig,
                  left=0.04, right=0.98, top=0.93, bottom=0.06,
                  hspace=0.6, wspace=0.32,
                  width_ratios=[1.9, 1, 1])

    ax_map = fig.add_subplot(gs[:, 0])
    ax_soc = [fig.add_subplot(gs[i % nrows, 1]) for i in range(nv)]
    ax_conv= fig.add_subplot(gs[:nrows//2+1, 2])
    ax_cmp = fig.add_subplot(gs[nrows//2+1:, 2])

    for ax in [ax_map, ax_conv, ax_cmp] + ax_soc:
        ax.set_facecolor(PAN)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors=TX, labelsize=7)

    # ══ BẢN ĐỒ ══
    total_viol = sum(vd['result']['viol'] for vd in vehicles_data)
    total_dist = sum(vd['result']['dist'] for vd in vehicles_data)
    tc = RED if total_viol > 0 else GRN
    ax_map.set_title(
        f'🚗×{nv}  EV Routing  |  {len(custs)} KH  |  '
        f'{total_dist:.1f} km tổng  |  TW-vi phạm: {total_viol}  '
        f'[SPACE=dừng  R=lại  +/-=tốc  Q=thoát]',
        color=tc, fontsize=9, fontweight='bold', pad=8)
    ax_map.set_xlim(-0.5, d['area']+0.5)
    ax_map.set_ylim(-0.5, d['area']+0.5)
    ax_map.set_xlabel('X (km)', color=TX, fontsize=8)
    ax_map.set_ylabel('Y (km)', color=TX, fontsize=8)
    ax_map.grid(True, color='#21262d', lw=0.5, alpha=0.7)

    # Depot
    ax_map.scatter(*depot, s=450, c=YEL, marker='*', zorder=8,
                   edgecolors='white', lw=1.8)
    ax_map.annotate('🏭 DEPOT', depot, xytext=(8, 8),
                    textcoords='offset points', color=YEL,
                    fontsize=10, fontweight='bold')

    # Trạm sạc
    for s in stas:
        col = GRN if s.station_type=='fast' else (YEL if s.station_type=='medium' else '#f0883e')
        ax_map.scatter(s.x, s.y, s=160, c=col, marker='^', zorder=5,
                       edgecolors='white', lw=0.9)
        ax_map.annotate(f'⚡{s.power_kw:.0f}kW', (s.x, s.y),
                        xytext=(4, -14), textcoords='offset points',
                        color=col, fontsize=6.5)

    # Khách hàng — tô màu theo xe được phân công
    cust_vehicle_map = {c.id: vd['color']
                        for vd in vehicles_data for c in vd['customers']}
    for c in custs:
        col  = cust_vehicle_map.get(c.id, TX)
        viol = any(vd['tw_viol'].get(c.id, False) for vd in vehicles_data)
        ax_map.scatter(c.x, c.y, s=100, c=col, marker='o', zorder=6,
                       edgecolors=RED if viol else 'white', lw=1.2)
        sfx = '❌' if viol else ''
        ax_map.annotate(f'KH{c.id}{sfx}', (c.x, c.y),
                        xytext=(4, 4), textcoords='offset points',
                        color=RED if viol else col, fontsize=6.5,
                        fontweight='bold')

    # Lộ trình nền (mờ)
    for vd in vehicles_data:
        r   = vd['result']['route']
        acs = vd['acs_obj']
        rx  = [acs.coord(n)[0] for n in r]
        ry  = [acs.coord(n)[1] for n in r]
        ax_map.plot(rx, ry, '--', color=vd['color'], lw=0.8, alpha=0.2, zorder=2)

    # Legend
    leg = [
        mpatches.Patch(color=YEL,      label='Depot'),
        mpatches.Patch(color=GRN,      label='Trạm nhanh 50kW'),
        mpatches.Patch(color=YEL,      label='Trạm TB 22kW'),
        mpatches.Patch(color='#f0883e',label='Trạm chậm 7.4kW'),
    ]
    for vd in vehicles_data:
        leg.append(mpatches.Patch(
            color=vd['color'],
            label=f"{vd['label']} ({len(vd['customers'])} KH, "
                  f"{vd['result']['dist']:.1f}km)"))
    ax_map.legend(handles=leg, loc='upper left',
                  facecolor=PAN, edgecolor='#30363d',
                  labelcolor=TX, fontsize=7, framealpha=0.9)

    # ── Đối tượng động ──
    car_dots   = []; car_trails = []; car_labels = []; info_boxes = []
    soc_lines  = []; soc_fills  = []

    for vi, vd in enumerate(vehicles_data):
        col = vd['color']
        dot,   = ax_map.plot([], [], 'o', ms=14, c=col,
                             mec='white', mew=2, zorder=10)
        trail, = ax_map.plot([], [], '-', lw=2.0, c=col,
                             alpha=0.7, zorder=9, solid_capstyle='round')
        lbl    = ax_map.text(0, 0, f'🚗{vi+1}', fontsize=10,
                              ha='center', va='center', zorder=11, color='white')
        # Info box vị trí
        y_pos = 0.97 - vi * (0.92 / max(nv, 1))
        ib    = ax_map.text(0.015, y_pos, '',
                            transform=ax_map.transAxes,
                            va='top', ha='left', color=TX, fontsize=7.5,
                            bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='#21262d',
                                      edgecolor=col, alpha=0.92),
                            zorder=12)
        car_dots.append(dot); car_trails.append(trail)
        car_labels.append(lbl); info_boxes.append(ib)

        # SOC panel
        ax = ax_soc[vi]
        ax.set_title(f'🔋 {vd["label"]}', color=col, fontsize=8, pad=2)
        ax.set_xlim(0, vd['total_frames'])
        ax.set_ylim(0, 105)
        ax.set_ylabel('SOC %', color=TX, fontsize=7)
        ax.axhline(d['soc_min'], color=RED,  ls='--', lw=1, alpha=0.7,
                   label=f'Min {d["soc_min"]}%')
        ax.axhline(d['soc_max'], color='#79c0ff', ls='--', lw=1, alpha=0.7,
                   label=f'Max {d["soc_max"]}%')
        ax.axhspan(0, d['soc_min'], color=RED, alpha=0.06)
        ax.legend(fontsize=6, facecolor=PAN, edgecolor='#30363d',
                  labelcolor=TX, loc='upper right')
        ln, = ax.plot([], [], lw=1.8, c=col)
        soc_lines.append(ln); soc_fills.append([None])

    # ══ CONVERGENCE ══
    ax_conv.set_title('📈 Hội Tụ ACS — Chi Phí Tốt Nhất Theo Vòng Lặp',
                      color=TX, fontsize=8, pad=4)
    ax_conv.set_xlabel('Vòng lặp (iteration)', color=TX, fontsize=7)
    ax_conv.set_ylabel('Chi phí (km + penalty)', color=TX, fontsize=7)
    for vd in vehicles_data:
        its   = [h['it']   for h in vd['acs_obj'].history]
        costs = [h['cost'] for h in vd['acs_obj'].history]
        ax_conv.plot(its, costs, color=vd['color'], lw=1.6,
                     label=vd['label'], alpha=0.9)
    ax_conv.legend(facecolor=PAN, edgecolor='#30363d',
                   labelcolor=TX, fontsize=7)
    ax_conv.text(0.5, 0.02,
                 'Bài báo: hội tụ trong 40-60 iter',
                 transform=ax_conv.transAxes, ha='center',
                 color='#8b949e', fontsize=6.5, style='italic')

    # ══ COMPARISON BAR ══
    ax_cmp.set_title('📊 So Sánh Hiệu Suất Các Xe',
                     color=TX, fontsize=8, pad=4)
    labels = [vd['label']          for vd in vehicles_data]
    dists  = [vd['result']['dist'] for vd in vehicles_data]
    viols  = [vd['result']['viol'] for vd in vehicles_data]
    ncha   = [vd['result']['ncha'] for vd in vehicles_data]
    colors = [vd['color']          for vd in vehicles_data]

    x = np.arange(len(vehicles_data)); w = 0.22
    b1 = ax_cmp.bar(x-w, dists, w, label='Khoảng cách (km)',
                    color=colors, alpha=0.85, edgecolor='white', lw=0.6)
    ax_cmp2 = ax_cmp.twinx()
    ax_cmp2.bar(x,    viols, w, label='Vi phạm TW',
                color=RED, alpha=0.6, edgecolor='white', lw=0.6)
    ax_cmp2.bar(x+w,  ncha,  w, label='Số lần sạc',
                color='#d2a8ff', alpha=0.75, edgecolor='white', lw=0.6)
    ax_cmp.set_xticks(x); ax_cmp.set_xticklabels(labels, color=TX, fontsize=7.5)
    ax_cmp.set_ylabel('km', color=TX, fontsize=7)
    ax_cmp2.set_ylabel('lần', color=TX, fontsize=7)
    ax_cmp2.tick_params(colors=TX, labelsize=6)
    for ax_ in [ax_cmp, ax_cmp2]:
        ax_.set_facecolor(PAN)
        for sp in ax_.spines.values(): sp.set_edgecolor('#30363d')
    h1, l1 = ax_cmp.get_legend_handles_labels()
    h2, l2 = ax_cmp2.get_legend_handles_labels()
    ax_cmp.legend(h1+h2, l1+l2, facecolor=PAN, edgecolor='#30363d',
                  labelcolor=TX, fontsize=6.5, loc='upper right')
    for bar in b1:
        h = bar.get_height()
        ax_cmp.text(bar.get_x() + bar.get_width()/2, h + 0.05,
                    f'{h:.1f}', ha='center', va='bottom',
                    color=TX, fontsize=6.5, fontweight='bold')

    # Tiêu đề tổng
    fig.suptitle(
        f"ACS Multi-Vehicle EV Routing  ·  {nv} xe  ·  {len(custs)} KH  ·  "
        f"Tổng {total_dist:.1f} km  ·  Vi phạm TW: {total_viol}  "
        f"[Donval et al. 2026]",
        color=tc, fontsize=11, fontweight='bold')

    # ══ STATE & EVENTS ══
    state = dict(paused=False, delay=d['anim_delay'])

    def _soc_color(s):
        return GRN if s > 50 else (YEL if s > d['soc_min'] else RED)

    def init():
        for dot in car_dots: dot.set_data([], [])
        for trail in car_trails: trail.set_data([], [])
        for ln in soc_lines: ln.set_data([], [])

    def update(_frame):
        if state['paused']: return

        for vi, vd in enumerate(vehicles_data):
            f  = vd['frame_ptr']
            tf = vd['total_frames']
            if f >= tf:
                dep_x, dep_y = vd['acs_obj'].coord(0)
                car_dots[vi].set_data([dep_x], [dep_y])
                car_labels[vi].set_position((dep_x, dep_y))
                continue

            cx   = float(vd['path_x'][f])
            cy   = float(vd['path_y'][f])
            csoc = float(vd['frame_soc'][min(f, len(vd['frame_soc'])-1)])
            ct   = float(vd['frame_t']  [min(f, len(vd['frame_t'])-1)])
            cni  = vd['frame_ni'][min(f, len(vd['frame_ni'])-1)]
            route= vd['result']['route']
            acs  = vd['acs_obj']
            col  = _soc_color(csoc)

            # Xe + trail
            car_dots[vi].set_color(col)
            car_dots[vi].set_data([cx], [cy])
            car_labels[vi].set_position((cx, cy))
            vd['trail_xs'].append(cx); vd['trail_ys'].append(cy)
            if len(vd['trail_xs']) > 80:
                del vd['trail_xs'][0]; del vd['trail_ys'][0]
            car_trails[vi].set_data(vd['trail_xs'], vd['trail_ys'])
            car_trails[vi].set_color(col)

            # SOC panel
            vd['_soc_xs'].append(f); vd['_soc_ys'].append(csoc)
            soc_lines[vi].set_data(vd['_soc_xs'], vd['_soc_ys'])
            soc_lines[vi].set_color(col)
            if soc_fills[vi][0]:
                try: soc_fills[vi][0].remove()
                except: pass
            soc_fills[vi][0] = ax_soc[vi].fill_between(
                vd['_soc_xs'], vd['_soc_ys'], alpha=0.15, color=col)

            # Info box
            node_now = route[min(cni, len(route)-1)]
            if node_now == 0:
                loc = '🏭 Depot'
            elif acs.is_cus(node_now):
                c   = vd['customers'][node_now - 1]
                vio = '❌' if vd['tw_viol'].get(node_now, False) else '✅'
                loc = f'🏠 KH-{c.id} {vio}'
            else:
                si  = node_now - 1 - acs.nc
                sta = stas[si]
                loc = f'⚡ Trạm-{sta.id} ({sta.power_kw:.0f}kW)'
            bar = '█'*int(csoc/10) + '░'*(10-int(csoc/10))
            info_boxes[vi].set_text(
                f"🚗 {vd['label']}\n"
                f"📍 {loc}\n"
                f"🔋[{bar}] {csoc:.0f}%\n"
                f"⏱ {ct:.0f} phút"
            )
            ec = RED if csoc < d['soc_min'] else vd['color']
            info_boxes[vi].get_bbox_patch().set_edgecolor(ec)
            vd['frame_ptr'] += 1

        # Reset khi tất cả xe xong
        if all(vd['frame_ptr'] >= vd['total_frames'] for vd in vehicles_data):
            for vi2, vd in enumerate(vehicles_data):
                vd['frame_ptr'] = 0
                vd['trail_xs'].clear(); vd['trail_ys'].clear()
                vd['_soc_xs'] = []; vd['_soc_ys'] = []
                for fh in soc_fills:
                    if fh[0]:
                        try: fh[0].remove()
                        except: pass
                        fh[0] = None

    def on_key(event):
        if event.key == ' ':
            state['paused'] = not state['paused']
            fig.canvas.manager.set_window_title(
                'ACS Multi-EV — ' +
                ('⏸ ĐÃ DỪNG (SPACE để tiếp tục)' if state['paused']
                 else '▶ ĐANG CHẠY'))
        elif event.key in ('r', 'R'):
            for vd in vehicles_data:
                vd['frame_ptr'] = 0
                vd['trail_xs'].clear(); vd['trail_ys'].clear()
                vd['_soc_xs'] = []; vd['_soc_ys'] = []
            state['paused'] = False
        elif event.key in ('+', '='):
            state['delay'] = max(15, state['delay'] - 10)
            ani.event_source.interval = state['delay']
        elif event.key == '-':
            state['delay'] = min(500, state['delay'] + 10)
            ani.event_source.interval = state['delay']
        elif event.key in ('q', 'Q', 'escape'):
            plt.close('all'); sys.exit(0)

    fig.canvas.mpl_connect('key_press_event', on_key)

    ani = animation.FuncAnimation(
        fig, update, init_func=init,
        frames=max_frames + 80,
        interval=d['anim_delay'],
        blit=False, repeat=True,
        cache_frame_data=False,
    )
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description='ACS Multi-Vehicle EV Routing (Donval et al. 2026)')
    parser.add_argument('--vehicles',  type=int, default=DEFAULT['n_vehicles'],
                        help=f'Số xe EV [1-{N_MAX_VEHICLES}] (mặc định: {DEFAULT["n_vehicles"]})')
    parser.add_argument('--customers', type=int, default=DEFAULT['n_customers'],
                        help=f'Tổng số khách hàng (mặc định: {DEFAULT["n_customers"]})')
    parser.add_argument('--stations',  type=int, default=DEFAULT['n_stations'],
                        help=f'Số trạm sạc (mặc định: {DEFAULT["n_stations"]})')
    parser.add_argument('--ants',      type=int, default=DEFAULT['n_ants'],
                        help=f'Số kiến / xe (mặc định: {DEFAULT["n_ants"]})')
    parser.add_argument('--iters',     type=int, default=DEFAULT['n_iter'],
                        help=f'Số vòng lặp ACS (mặc định: {DEFAULT["n_iter"]})')
    parser.add_argument('--seed',      type=int, default=DEFAULT['seed'],
                        help=f'Random seed (mặc định: {DEFAULT["seed"]})')
    return parser.parse_args()


def main():
    args = parse_args()

    d = DEFAULT.copy()
    d['n_vehicles']  = max(1, min(N_MAX_VEHICLES, args.vehicles))
    d['n_customers'] = max(d['n_vehicles'], args.customers)
    d['n_stations']  = max(2, args.stations)
    d['n_ants']      = args.ants
    d['n_iter']      = args.iters
    d['seed']        = args.seed

    ev = EV(d)

    print_header()
    print_params(d, ev)

    # Sinh dữ liệu
    depot, custs, stas = gen_data(d)

    # Phân công khách hàng
    print("━"*60)
    print("  🔧 Đang phân công khách hàng...")
    groups = assign_customers(depot, custs, d['n_vehicles'],
                               d['capacity'], d['seed'])
    print_assignment(groups, d)

    # Chạy ACS từng xe
    vehicles_data = []
    print("━"*60)
    print("  🐜 CHẠY ACS CHO TỪNG XE")
    print("━"*60)

    for vi in range(d['n_vehicles']):
        if not groups[vi]:
            print(f"  ⚠ Xe-{vi+1} không có khách hàng, bỏ qua.")
            continue
        color = VEHICLE_COLORS[vi % len(VEHICLE_COLORS)]
        label = f'Xe-{vi+1}'
        print(f"\n  {label} ({len(groups[vi])} KH, tải "
              f"{sum(c.demand for c in groups[vi]):.1f} kg)...")

        t0  = time.time()
        acs = SingleVehicleACS(vi, depot, groups[vi], stas, ev, d)
        res = acs.run()
        dt  = time.time() - t0

        print(f"  ✓ Dist={res['dist']:.2f}km  "
              f"Vi phạm={res['viol']}  Sạc={res['ncha']}  "
              f"Thời gian={dt:.1f}s")

        vd = dict(acs_obj=acs, result=res,
                  customers=groups[vi], color=color, label=label)
        vehicles_data.append(vd)
        print_vehicle_result(vi, vd, ev, d)

    # Bảng tổng kết & giải thích
    print_comparison(vehicles_data, ev, d)

    # Animation
    print("  🖥  Mở animation... (đóng cửa sổ hoặc nhấn Q để thoát)")
    run_animation(depot, custs, stas, vehicles_data, d)


if __name__ == '__main__':
    main()
