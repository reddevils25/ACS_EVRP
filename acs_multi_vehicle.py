import math, random, sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from itertools import cycle
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════
#  THAM SỐ MẶC ĐỊNH — MULTI-VEHICLE
# ══════════════════════════════════════════════════════════════════
DEFAULT = dict(
    seed         = 42,
    n_customers  = 20,      # tổng số khách hàng (chia đều cho xe)
    n_stations   = 8,
    n_vehicles   = 3,       # số xe điện
    battery_kwh  = 28.2,
    mass_kg      = 9000,
    speed_kmh    = 30.0,
    soc_min      = 20.0,
    soc_max      = 80.0,
    n_ants       = 30,
    n_iter       = 80,
    rho          = 0.5,
    phi          = 0.1,
    area         = 12.0,
    anim_delay   = 55,
    capacity     = 200.0,   # tải trọng tối đa mỗi xe
)

# Màu riêng cho từng xe
VEHICLE_COLORS = ['#58a6ff', '#3fb950', '#f0883e', '#d2a8ff', '#ffa657']

# ══════════════════════════════════════════════════════════════════
#  DỮ LIỆU
# ══════════════════════════════════════════════════════════════════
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
    def __init__(self, d):
        self.bat  = d['battery_kwh']; self.mass = d['mass_kg']
        self.spd  = d['speed_kmh'];   self.smin = d['soc_min']
        self.smax = d['soc_max'];     self.cap  = d['capacity']
        self.drag = 4.9; self.cr = 0.012; self.eff = 0.90
        self.rho_air = 1.225; self.g = 9.81
        v = self.spd / 3.6
        self._P = v * (self.mass*self.g*self.cr + 0.5*self.rho_air*v**2*self.drag)
        self._v = v

    def kwh(self, dist):
        if dist <= 0: return 0.0
        return max(self._P * (dist*1000/self._v) * self.eff / 3_600_000, 0.0)

    def kwh_arr(self, dist_arr):
        out = np.where(dist_arr > 0,
                       self._P * (dist_arr*1000/self._v) * self.eff / 3_600_000, 0.0)
        return np.maximum(out, 0.0)

    def charge_min(self, soc_now, power_kw):
        needed = (self.smax - soc_now) / 100 * self.bat
        return max(needed / power_kw * 60, 0.0) if power_kw > 0 else 0.0


def gen_data(d):
    random.seed(d['seed']); np.random.seed(d['seed'])
    area = d['area']; depot = (area/2, area/2)
    custs = []
    for i in range(d['n_customers']):
        x, y  = random.uniform(.5, area-.5), random.uniform(.5, area-.5)
        tw_s  = random.uniform(60, 480)
        custs.append(Customer(i+1, x, y, tw_s,
                              tw_s + random.uniform(30, 90),
                              random.uniform(5, 15),
                              random.uniform(10, 50)))
    custs.sort(key=lambda c: c.tw_start)
    for i, c in enumerate(custs): c.id = i+1

    stas = []
    for i in range(d['n_stations']):
        x, y = random.uniform(.5, area-.5), random.uniform(.5, area-.5)
        pw   = random.choice([7.4, 22.0, 50.0])
        sty  = 'slow' if pw <= 7.4 else ('medium' if pw <= 22 else 'fast')
        stas.append(Station(i+1, x, y, pw, sty))
    return depot, custs, stas


# ══════════════════════════════════════════════════════════════════
#  PHÂN CÔNG KHÁCH HÀNG — chia theo khu vực + tải trọng
# ══════════════════════════════════════════════════════════════════
def assign_customers(depot, custs, n_vehicles, capacity):
    """
    Phân khách hàng cho xe bằng cách gom cụm theo vị trí địa lý
    (k-means đơn giản), sau đó cân bằng tải trọng.
    """
    nc = len(custs)
    # Khởi tạo tâm ngẫu nhiên
    centers = [(random.uniform(1, 11), random.uniform(1, 11))
               for _ in range(n_vehicles)]

    for _ in range(20):  # k-means iterations
        groups = [[] for _ in range(n_vehicles)]
        for c in custs:
            dists = [math.hypot(c.x - cx, c.y - cy) for cx, cy in centers]
            groups[np.argmin(dists)].append(c)
        # Cập nhật tâm
        for k in range(n_vehicles):
            if groups[k]:
                centers[k] = (
                    sum(c.x for c in groups[k]) / len(groups[k]),
                    sum(c.y for c in groups[k]) / len(groups[k])
                )

    # Cân bằng tải: nếu xe nào vượt capacity, chuyển khách sang xe nhẹ hơn
    for _ in range(50):
        changed = False
        for k in range(n_vehicles):
            load = sum(c.demand for c in groups[k])
            if load > capacity and len(groups[k]) > 1:
                # Chuyển khách xa nhất sang xe gần nhất
                cx, cy = centers[k]
                farthest = max(groups[k], key=lambda c: math.hypot(c.x-cx, c.y-cy))
                # Tìm xe còn chỗ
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

    # Đảm bảo không có nhóm rỗng
    all_custs = [c for g in groups for c in g]
    for k in range(n_vehicles):
        if not groups[k] and all_custs:
            # Lấy từ nhóm đông nhất
            biggest = max(range(n_vehicles), key=lambda i: len(groups[i]))
            if groups[biggest]:
                groups[k].append(groups[biggest].pop())

    return groups


# ══════════════════════════════════════════════════════════════════
#  PHEROMONE ĐỘNG
# ══════════════════════════════════════════════════════════════════
def f_soc(s):
    return 0.001 if s >= 80 else min(10 / max(s**3, 1e-9), 200)

def dyn_ph(soc, dist_s, time_r, pw):
    g = 1 / max(dist_s, 0.01)
    L = (pw - 3.8) / (300 - 3.8)
    h = L if time_r <= 0.33 else (1-L if time_r > 0.66 else max(.5-L, 0))
    return 3 * f_soc(soc) * g * h


# ══════════════════════════════════════════════════════════════════
#  ACS ĐƠN XE (giữ nguyên logic gốc, dùng cho từng vehicle)
# ══════════════════════════════════════════════════════════════════
class SingleVehicleACS:
    def __init__(self, vehicle_id, depot, custs, stas, ev, d):
        self.vid    = vehicle_id
        self.depot  = depot
        self.C      = custs
        self.S      = stas
        self.ev     = ev
        self.nc     = len(custs)
        self.ns     = len(stas)
        self.nn     = 1 + self.nc + self.ns
        self.na     = d['n_ants']
        self.ni     = d['n_iter']
        self.rho    = d['rho']
        self.phi    = d['phi']
        self._build_coords()
        self._build_D()
        self._build_eta()
        self._build_kwh()
        self.tau0   = 1 / (self.nn * max(float(np.mean(self.D[self.D>0])), 1e-6))
        self.tau    = np.full((self.nn, self.nn), self.tau0)
        self.best   = None
        self.history= []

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
            self.eta = np.where(self.D > 0, 1.0/self.D, 0.0)

    def _build_kwh(self):
        self.KWH = self.ev.kwh_arr(self.D)

    def is_sta(self, n): return n > self.nc
    def is_cus(self, n): return 0 < n <= self.nc

    def _sigmoid(self, e, is_sta):
        thr = self.ev.bat * self.ev.smin / 100
        sig = 1 / (1 + math.exp(max(-500, min(500, -(e - thr)))))
        return (1-sig) if is_sta else sig

    def _pick_sta(self, cur, soc, t, cus):
        if self.ns == 0: return None
        sta_ids = np.arange(self.nc+1, self.nn)
        ds      = self.D[cur, sta_ids]
        pws     = np.array([s.power_kw for s in self.S])
        ratio   = max(0, min(1, 1-(cus.tw_end-t)/max(cus.tw_end, 1)))
        dp      = np.array([dyn_ph(soc, float(ds[i]), ratio, float(pws[i]))
                            for i in range(self.ns)])
        ef      = self._sigmoid(soc/100*self.ev.bat, True)
        scores  = (self.tau[cur, sta_ids] + dp) * self.eta[cur, sta_ids] * ef
        tot     = scores.sum()
        if tot <= 0: return random.randrange(self.ns)
        return int(np.random.choice(self.ns, p=scores/tot))

    def _build(self):
        route = [0]; soc = 100.0; t = 0.0; viol = 0; cur = 0
        soc_h = [100.0]; t_h = [0.0]; battery_events = []
        total_dem = 0.0

        for ci in range(self.nc):
            nid  = ci+1; cus = self.C[ci]
            need_pct = self.KWH[cur, nid] / self.ev.bat * 100

            if soc - need_pct < self.ev.smin:
                si = self._pick_sta(cur, soc, t, cus)
                if si is not None:
                    sn  = si + self.nc + 1; sta = self.S[si]
                    soc -= self.KWH[cur, sn] / self.ev.bat * 100
                    if soc < self.ev.smin:
                        battery_events.append(dict(
                            node=sn, soc=round(soc, 1), t=round(t, 1),
                            msg=f'⚠ Pin {soc:.1f}% < {self.ev.smin}% tại Trạm {si+1}'
                        ))
                    t  += self.D[cur, sn] / self.ev.spd * 60
                    t  += self.ev.charge_min(soc, sta.power_kw)
                    soc = self.ev.smax
                    route.append(sn); cur = sn
                    soc_h.append(soc); t_h.append(t)

            soc = max(soc - self.KWH[cur, nid] / self.ev.bat * 100, 0.0)
            t  += self.D[cur, nid] / self.ev.spd * 60
            if t < cus.tw_start: t = cus.tw_start
            if t > cus.tw_end:
                viol += 1
                battery_events.append(dict(
                    node=nid, soc=round(soc, 1), t=round(t, 1),
                    msg=f'❌ KH{cus.id} đến {t:.0f}ph, cửa sổ {cus.tw_start:.0f}–{cus.tw_end:.0f}ph'
                ))
            t         += cus.service_time
            total_dem += cus.demand
            route.append(nid); cur = nid
            soc_h.append(soc); t_h.append(t)

        soc = max(soc - self.KWH[cur, 0] / self.ev.bat * 100, 0.0)
        t  += self.D[cur, 0] / self.ev.spd * 60
        route.append(0); soc_h.append(soc); t_h.append(t)
        dist = float(sum(self.D[route[i], route[i+1]] for i in range(len(route)-1)))

        return dict(route=route, soc_h=soc_h, t_h=t_h, viol=viol,
                    dist=dist, time=t, total_dem=total_dem,
                    ncha=sum(1 for n in route if self.is_sta(n)),
                    battery_events=battery_events)

    def _upd_g(self, r, cost):
        delta = 1 / max(cost, 1e-6)
        for i in range(len(r)-1):
            a, b = r[i], r[i+1]
            self.tau[a, b] = (1-self.rho)*self.tau[a, b] + self.rho*delta
            self.tau[b, a] = self.tau[a, b]

    def run(self):
        bv, bc = float('inf'), float('inf')
        for it in range(self.ni):
            sols = []
            for _ in range(self.na):
                res  = self._build()
                cost = res['dist'] + res['viol'] * 10
                if res['viol'] == 0:
                    r = res['route']
                    for i in range(len(r)-1):
                        a, b = r[i], r[i+1]
                        self.tau[a, b] = (1-self.phi)*self.tau[a, b] + self.phi*self.tau0
                        self.tau[b, a] = self.tau[a, b]
                sols.append((cost, res))
            sols.sort(key=lambda x: (x[1]['viol'], x[0]))
            bc2, br = sols[0]
            if br['viol'] < bv or (br['viol'] == bv and bc2 < bc):
                bv, bc = br['viol'], bc2; self.best = br
            self._upd_g(self.best['route'], bc)
            self.history.append(dict(it=it, cost=bc, viol=bv))
        return self.best


# ══════════════════════════════════════════════════════════════════
#  ĐƯỜNG ĐI MỊN
# ══════════════════════════════════════════════════════════════════
def build_path(route, coord_fn, steps=50):
    path_x, path_y, seg_info = [], [], []
    for i in range(len(route)-1):
        x0, y0 = coord_fn(route[i])
        x1, y1 = coord_fn(route[i+1])
        tt = np.linspace(0, 1, steps, endpoint=False)
        t2 = tt*tt*(3 - 2*tt)
        path_x.extend((x0 + (x1-x0)*t2).tolist())
        path_y.extend((y0 + (y1-y0)*t2).tolist())
        seg_info.append((len(path_x)-steps, len(path_x)-1, route[i+1]))
    path_x.append(coord_fn(route[-1])[0])
    path_y.append(coord_fn(route[-1])[1])
    return path_x, path_y, seg_info


# ══════════════════════════════════════════════════════════════════
#  ANIMATION MULTI-VEHICLE
# ══════════════════════════════════════════════════════════════════
def run_animation(depot, custs, stas, vehicles_data, d):
    """
    vehicles_data: list of dict với keys:
        acs_obj, result, customers, color, label
    """
    BG='#0d1117'; PAN='#161b22'; TX='#e6edf3'
    RED='#f85149'; YEL='#d29922'; GRN='#3fb950'

    nv    = len(vehicles_data)
    STEPS = 50

    # ── Precompute paths & frame data cho từng xe ──
    for vd in vehicles_data:
        r   = vd['result']
        acs = vd['acs_obj']
        px, py, si = build_path(r['route'], acs.coord, STEPS)
        vd['path_x'] = px; vd['path_y'] = py; vd['seg_info'] = si

        # Nội suy SOC theo frame
        fsoc, ft, fni = [], [], []
        soc_h = r['soc_h']; t_h = r['t_h']
        for seg_i, (f0, f1, nid) in enumerate(si):
            s0 = soc_h[min(seg_i,   len(soc_h)-1)]
            s1 = soc_h[min(seg_i+1, len(soc_h)-1)]
            t0 = t_h  [min(seg_i,   len(t_h)-1)]
            t1 = t_h  [min(seg_i+1, len(t_h)-1)]
            fsoc.extend(np.linspace(s0, s1, STEPS).tolist())
            ft  .extend(np.linspace(t0, t1, STEPS).tolist())
            fni .extend([seg_i]*STEPS)
        fsoc.append(soc_h[-1]); ft.append(t_h[-1]); fni.append(len(r['route'])-2)
        vd['frame_soc'] = fsoc
        vd['frame_t']   = ft
        vd['frame_ni']  = fni
        vd['total_frames'] = len(px)
        vd['frame_ptr'] = 0
        vd['trail_xs']  = []
        vd['trail_ys']  = []

        # TW violations
        tw_viol = {}
        for n in r['route']:
            if acs.is_cus(n):
                c   = vd['customers'][n-1]
                idx = next(i for i, nd in enumerate(r['route']) if nd==n)
                ti  = t_h[min(idx, len(t_h)-1)]
                tw_viol[n] = (ti > c.tw_end)
        vd['tw_viol'] = tw_viol

    max_frames = max(vd['total_frames'] for vd in vehicles_data)

    # ── Figure layout: bản đồ lớn + panels bên phải ──
    fig = plt.figure(figsize=(18, 10), facecolor=BG)
    fig.canvas.manager.set_window_title('ACS Multi-Vehicle EV Routing — So Sánh Lộ Trình')

    # Left: map. Right: nv SOC panels + convergence + summary
    gs = GridSpec(nv+2, 3, figure=fig,
                  left=0.04, right=0.98, top=0.93, bottom=0.06,
                  hspace=0.55, wspace=0.35,
                  width_ratios=[1.8, 1, 1])

    ax_map = fig.add_subplot(gs[:, 0])
    ax_soc_panels = [fig.add_subplot(gs[i, 1]) for i in range(nv)]
    ax_conv = fig.add_subplot(gs[:nv//2+1, 2])
    ax_cmp  = fig.add_subplot(gs[nv//2+1:, 2])

    for ax in [ax_map, ax_conv, ax_cmp] + ax_soc_panels:
        ax.set_facecolor(PAN)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors=TX, labelsize=8)

    # ══ BẢN ĐỒ ══
    ax_map.set_title(
        '🚗🚗🚗  Multi-Vehicle EV Routing  [SPACE=dừng  R=lại  +/-=tốc  Q=thoát]',
        color=TX, fontsize=10, fontweight='bold', pad=8)
    ax_map.set_xlim(-0.5, d['area']+0.5)
    ax_map.set_ylim(-0.5, d['area']+0.5)
    ax_map.set_xlabel('X (km)', color=TX, fontsize=9)
    ax_map.set_ylabel('Y (km)', color=TX, fontsize=9)
    ax_map.grid(True, color='#21262d', lw=0.6, alpha=0.7)

    # Depot
    ax_map.scatter(*depot, s=400, c=YEL, marker='*', zorder=8,
                   edgecolors='white', lw=1.8)
    ax_map.annotate('🏭 DEPOT', depot, xytext=(7, 7),
                    textcoords='offset points', color=YEL,
                    fontsize=10, fontweight='bold')

    # Trạm sạc
    for s in stas:
        col = GRN if s.station_type=='fast' else (YEL if s.station_type=='medium' else '#f0883e')
        ax_map.scatter(s.x, s.y, s=180, c=col, marker='^', zorder=5,
                       edgecolors='white', lw=0.9)
        ax_map.annotate(f'⚡{s.power_kw:.0f}kW', (s.x, s.y),
                        xytext=(4, -14), textcoords='offset points',
                        color=col, fontsize=7)

    # Khách hàng — tô màu theo xe được phân công
    cust_vehicle_map = {}
    for vd in vehicles_data:
        for c in vd['customers']:
            cust_vehicle_map[c.id] = vd['color']

    for c in custs:
        col = cust_vehicle_map.get(c.id, TX)
        viol = any(vd['tw_viol'].get(c.id, False) for vd in vehicles_data)
        ec   = RED if viol else col
        ax_map.scatter(c.x, c.y, s=110, c=col, marker='o', zorder=6,
                       edgecolors=RED if viol else 'white', lw=1.3)
        suffix = '❌' if viol else ''
        ax_map.annotate(f'KH{c.id}{suffix}', (c.x, c.y),
                        xytext=(4, 4), textcoords='offset points',
                        color=ec, fontsize=7, fontweight='bold')

    # Lộ trình nền (mờ)
    for vd in vehicles_data:
        r = vd['result']['route']; acs = vd['acs_obj']
        rx = [acs.coord(n)[0] for n in r]
        ry = [acs.coord(n)[1] for n in r]
        ax_map.plot(rx, ry, '--', color=vd['color'], lw=0.9, alpha=0.25, zorder=2)

    # Legend xe
    leg_handles = [
        mpatches.Patch(color=YEL, label='Depot'),
        mpatches.Patch(color=GRN, label='Trạm sạc nhanh'),
        mpatches.Patch(color='#f0883e', label='Trạm sạc chậm'),
    ]
    for vd in vehicles_data:
        leg_handles.append(mpatches.Patch(color=vd['color'],
                           label=f"{vd['label']} ({len(vd['customers'])} KH)"))
    ax_map.legend(handles=leg_handles, loc='upper left',
                  facecolor=PAN, edgecolor='#30363d',
                  labelcolor=TX, fontsize=7.5)

    # ── Đối tượng động: mỗi xe 1 dot + trail + label ──
    car_dots   = []
    car_trails = []
    car_labels = []
    info_boxes = []

    for vi, vd in enumerate(vehicles_data):
        col = vd['color']
        dot,   = ax_map.plot([], [], 'o', ms=16, c=col,
                             mec='white', mew=2, zorder=10)
        trail, = ax_map.plot([], [], '-', lw=2.2, c=col, alpha=0.7, zorder=9,
                             solid_capstyle='round')
        lbl    = ax_map.text(0, 0, f'🚗{vi+1}', fontsize=11,
                              ha='center', va='center', zorder=11, color='white')
        # Info box riêng mỗi xe
        ib = ax_map.text(0.02, 0.97 - vi*0.22, '',
                         transform=ax_map.transAxes,
                         va='top', ha='left', color=TX, fontsize=8,
                         bbox=dict(boxstyle='round,pad=0.35',
                                   facecolor='#21262d', edgecolor=col, alpha=0.92),
                         zorder=12)
        car_dots.append(dot); car_trails.append(trail)
        car_labels.append(lbl); info_boxes.append(ib)

    # ══ SOC PANELS ══
    soc_lines = []
    soc_fill_hs = []
    for vi, vd in enumerate(vehicles_data):
        col = vd['color']
        ax  = ax_soc_panels[vi]
        ax.set_title(f'🔋 {vd["label"]} — SOC',
                     color=col, fontsize=8, fontweight='bold', pad=3)
        ax.set_xlim(0, vd['total_frames'])
        ax.set_ylim(0, 105)
        ax.set_ylabel('%', color=TX, fontsize=7)
        ax.axhline(20, color=RED, ls='--', lw=1, alpha=0.7)
        ax.axhline(80, color='#58a6ff', ls='--', lw=1, alpha=0.7)
        ax.axhspan(0, 20, color=RED, alpha=0.07)
        ln, = ax.plot([], [], lw=2, c=col)
        soc_lines.append(ln)
        soc_fill_hs.append([None])

    # ══ CONVERGENCE PANEL ══
    ax_conv.set_title('📈 So Sánh Hội Tụ ACS', color=TX,
                      fontsize=9, fontweight='bold', pad=4)
    ax_conv.set_xlabel('Vòng lặp', color=TX, fontsize=8)
    ax_conv.set_ylabel('Chi phí', color=TX, fontsize=8)
    for vd in vehicles_data:
        its   = [h['it']   for h in vd['acs_obj'].history]
        costs = [h['cost'] for h in vd['acs_obj'].history]
        ax_conv.plot(its, costs, color=vd['color'], lw=1.8,
                     label=vd['label'], alpha=0.9)
    ax_conv.legend(facecolor=PAN, edgecolor='#30363d',
                   labelcolor=TX, fontsize=7.5)

    # ══ COMPARISON PANEL (bar chart) ══
    ax_cmp.set_title('📊 So Sánh Tổng Kết', color=TX,
                     fontsize=9, fontweight='bold', pad=4)
    labels  = [vd['label']       for vd in vehicles_data]
    dists   = [vd['result']['dist'] for vd in vehicles_data]
    viols   = [vd['result']['viol'] for vd in vehicles_data]
    ncha    = [vd['result']['ncha'] for vd in vehicles_data]
    colors  = [vd['color']       for vd in vehicles_data]

    x  = np.arange(len(vehicles_data))
    w  = 0.25
    b1 = ax_cmp.bar(x - w, dists, w, label='Khoảng cách (km)',
                    color=colors, alpha=0.85, edgecolor='white', lw=0.7)
    ax_cmp2 = ax_cmp.twinx()
    b2 = ax_cmp2.bar(x,     viols, w, label='Vi phạm TW',
                     color=RED, alpha=0.6, edgecolor='white', lw=0.7)
    b3 = ax_cmp2.bar(x + w, ncha,  w, label='Số lần sạc',
                     color='#d2a8ff', alpha=0.75, edgecolor='white', lw=0.7)
    ax_cmp.set_xticks(x); ax_cmp.set_xticklabels(labels, color=TX, fontsize=8)
    ax_cmp.set_ylabel('km', color=TX, fontsize=8)
    ax_cmp2.set_ylabel('số lần', color=TX, fontsize=8)
    ax_cmp2.tick_params(colors=TX, labelsize=7)
    for ax_ in [ax_cmp, ax_cmp2]:
        ax_.set_facecolor(PAN)
        for sp in ax_.spines.values(): sp.set_edgecolor('#30363d')
    lines1, labs1 = ax_cmp.get_legend_handles_labels()
    lines2, labs2 = ax_cmp2.get_legend_handles_labels()
    ax_cmp.legend(lines1+lines2, labs1+labs2,
                  facecolor=PAN, edgecolor='#30363d',
                  labelcolor=TX, fontsize=7, loc='upper right')

    # Thêm value labels lên bars
    for bar_group in [b1]:
        for bar in bar_group:
            h = bar.get_height()
            ax_cmp.text(bar.get_x() + bar.get_width()/2, h + 0.05,
                        f'{h:.1f}', ha='center', va='bottom',
                        color=TX, fontsize=7, fontweight='bold')

    # Tiêu đề tổng
    total_viol = sum(vd['result']['viol'] for vd in vehicles_data)
    total_dist = sum(vd['result']['dist'] for vd in vehicles_data)
    tc = RED if total_viol > 0 else TX
    fig.suptitle(
        f"ACS Multi-Vehicle EV Routing  ·  {nv} xe  ·  {len(custs)} khách hàng  ·  "
        f"Tổng {total_dist:.1f} km  ·  Vi phạm: {total_viol}",
        color=tc, fontsize=12, fontweight='bold')

    # ══ STATE ══
    state = dict(paused=False, delay=d['anim_delay'])

    def init():
        for dot in car_dots: dot.set_data([], [])
        for trail in car_trails: trail.set_data([], [])
        for ln in soc_lines: ln.set_data([], [])
        for lbl in car_labels: lbl.set_position((0, 0))
        for ib in info_boxes: ib.set_text('')

    def _soc_color(s):
        return GRN if s > 50 else (YEL if s > 20 else RED)

    def update(frame_arg):
        if state['paused']: return

        for vi, vd in enumerate(vehicles_data):
            f  = vd['frame_ptr']
            tf = vd['total_frames']
            if f >= tf:
                # Xe đã xong — hiện ở depot
                dep_x, dep_y = vd['acs_obj'].coord(0)
                car_dots[vi].set_data([dep_x], [dep_y])
                car_labels[vi].set_position((dep_x, dep_y))
                continue

            cx    = float(vd['path_x'][f])
            cy    = float(vd['path_y'][f])
            csoc  = float(vd['frame_soc'][min(f, len(vd['frame_soc'])-1)])
            ct    = float(vd['frame_t']  [min(f, len(vd['frame_t'])-1)])
            cur_ni= vd['frame_ni'][min(f, len(vd['frame_ni'])-1)]
            route = vd['result']['route']
            acs   = vd['acs_obj']
            col   = _soc_color(csoc)

            # Xe + trail
            car_dots[vi].set_color(col)
            car_dots[vi].set_data([cx], [cy])
            car_labels[vi].set_position((cx, cy))

            vd['trail_xs'].append(cx); vd['trail_ys'].append(cy)
            if len(vd['trail_xs']) > 70:
                del vd['trail_xs'][0]; del vd['trail_ys'][0]
            car_trails[vi].set_data(vd['trail_xs'], vd['trail_ys'])
            car_trails[vi].set_color(col)

            # SOC panel
            soc_xs = getattr(vd, '_soc_xs', None)
            if soc_xs is None:
                vd['_soc_xs'] = []; vd['_soc_ys'] = []
            vd['_soc_xs'].append(f); vd['_soc_ys'].append(csoc)
            soc_lines[vi].set_data(vd['_soc_xs'], vd['_soc_ys'])
            soc_lines[vi].set_color(col)
            if soc_fill_hs[vi][0]:
                try: soc_fill_hs[vi][0].remove()
                except: pass
            soc_fill_hs[vi][0] = ax_soc_panels[vi].fill_between(
                vd['_soc_xs'], vd['_soc_ys'], alpha=0.15, color=col)

            # Info box
            node_now = route[min(cur_ni, len(route)-1)]
            if node_now == 0:
                loc = '🏭 Depot'
            elif acs.is_cus(node_now):
                c   = vd['customers'][node_now-1]
                vio = '❌' if vd['tw_viol'].get(node_now, False) else '✅'
                loc = f'🏠 KH-{c.id} {vio}'
            else:
                si  = node_now - 1 - acs.nc
                loc = f'⚡ Trạm-{stas[si].id}'
            bar = '█'*int(csoc/10) + '░'*(10-int(csoc/10))
            info_boxes[vi].set_text(
                f"🚗 {vd['label']}\n"
                f"📍 {loc}\n"
                f"🔋{bar} {csoc:.0f}%\n"
                f"⏱ {ct:.0f}ph"
            )
            ec = RED if (csoc<20 or vd['tw_viol'].get(node_now, False)) else vd['color']
            info_boxes[vi].get_bbox_patch().set_edgecolor(ec)

            vd['frame_ptr'] += 1

        # Reset khi tất cả xe xong
        if all(vd['frame_ptr'] >= vd['total_frames'] for vd in vehicles_data):
            for vd in vehicles_data:
                vd['frame_ptr'] = 0
                vd['trail_xs'].clear(); vd['trail_ys'].clear()
                vd['_soc_xs'] = []; vd['_soc_ys'] = []
                for fh in soc_fill_hs:
                    if fh[0]:
                        try: fh[0].remove()
                        except: pass
                        fh[0] = None

    def on_key(event):
        if event.key == ' ':
            state['paused'] = not state['paused']
            fig.canvas.manager.set_window_title(
                'ACS Multi-Vehicle — ' + ('⏸ ĐÃ DỪNG' if state['paused'] else '▶ CHẠY'))
        elif event.key in ('r', 'R'):
            for vd in vehicles_data:
                vd['frame_ptr'] = 0
                vd['trail_xs'].clear(); vd['trail_ys'].clear()
                vd['_soc_xs'] = []; vd['_soc_ys'] = []
            state['paused'] = False
        elif event.key in ('+', '='):
            state['delay'] = max(20, state['delay'] - 10)
            ani.event_source.interval = state['delay']
        elif event.key == '-':
            state['delay'] = min(500, state['delay'] + 10)
            ani.event_source.interval = state['delay']
        elif event.key in ('q', 'Q', 'escape'):
            plt.close('all'); sys.exit(0)

    fig.canvas.mpl_connect('key_press_event', on_key)

    ani = animation.FuncAnimation(
        fig, update, init_func=init,
        frames=max_frames + 60,
        interval=d['anim_delay'],
        blit=False, repeat=True,
        cache_frame_data=False
    )
    plt.show()


# ══════════════════════════════════════════════════════════════════
#  IN BẢNG SO SÁNH
# ══════════════════════════════════════════════════════════════════
def print_comparison(vehicles_data):
    print("\n" + "═"*70)
    print("  📊 BẢNG SO SÁNH KẾT QUẢ CÁC XE")
    print("═"*70)
    print(f"  {'Xe':<12} {'KH':>4} {'Km':>8} {'Thời gian':>12} "
          f"{'Sạc':>6} {'Vi phạm':>9} {'Tải':>8}")
    print("  " + "─"*60)

    best_dist = min(vd['result']['dist'] for vd in vehicles_data)
    best_viol = min(vd['result']['viol'] for vd in vehicles_data)

    for vd in vehicles_data:
        r   = vd['result']
        nc  = len(vd['customers'])
        dm  = r['total_dem']
        tag_d = ' ★' if r['dist']  == best_dist else ''
        tag_v = ' ✓' if r['viol']  == best_viol else ''
        print(f"  {vd['label']:<12} {nc:>4} {r['dist']:>8.2f} "
              f"{r['time']:>12.1f} {r['ncha']:>6} "
              f"{r['viol']:>9}{tag_v}  {dm:>7.1f}{tag_d}")

    print("  " + "─"*60)
    print(f"  {'TỔNG':<12} {sum(len(vd['customers']) for vd in vehicles_data):>4} "
          f"{sum(vd['result']['dist'] for vd in vehicles_data):>8.2f} "
          f"{'':>12} "
          f"{sum(vd['result']['ncha'] for vd in vehicles_data):>6} "
          f"{sum(vd['result']['viol'] for vd in vehicles_data):>9}")
    print("═"*70)

    # Xác định xe tốt nhất
    scores = []
    for vd in vehicles_data:
        r = vd['result']
        # Score: thấp = tốt (chuẩn hóa dist + penalty vi phạm)
        scores.append(r['dist'] + r['viol']*10 + r['ncha']*0.5)
    best_idx = np.argmin(scores)
    print(f"\n  🏆 Xe tốt nhất: {vehicles_data[best_idx]['label']}")
    print(f"     Lý do: ít vi phạm TW + khoảng cách ngắn + ít dừng sạc\n")


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    d = DEFAULT.copy()
    print("═"*60)
    print("  🚗 ACS MULTI-VEHICLE EV ROUTING")
    print("═"*60)
    print(f"  Số xe       : {d['n_vehicles']}")
    print(f"  Khách hàng  : {d['n_customers']}")
    print(f"  Trạm sạc    : {d['n_stations']}")
    print(f"  Pin         : {d['battery_kwh']} kWh")
    print(f"  Tốc độ      : {d['speed_kmh']} km/h")
    print(f"  SOC min     : {d['soc_min']}%")
    print(f"  Kiến/xe     : {d['n_ants']}  ·  Vòng lặp: {d['n_iter']}")
    print()

    depot, custs, stas = gen_data(d)
    ev = EV(d)

    # Phân công khách hàng cho xe
    print("  📦 Phân công khách hàng cho các xe (k-means + cân bằng tải)...")
    groups = assign_customers(depot, custs, d['n_vehicles'], d['capacity'])

    vehicles_data = []
    for vi in range(d['n_vehicles']):
        if not groups[vi]:
            print(f"  ⚠ Xe {vi+1} không có khách hàng, bỏ qua.")
            continue
        color = VEHICLE_COLORS[vi % len(VEHICLE_COLORS)]
        label = f'Xe-{vi+1}'
        print(f"  {label}: {len(groups[vi])} khách hàng  "
              f"(tải: {sum(c.demand for c in groups[vi]):.1f})")
        vehicles_data.append(dict(
            acs_obj  = None,
            result   = None,
            customers= groups[vi],
            color    = color,
            label    = label,
        ))

    print()
    # Chạy ACS cho từng xe song song (tuần tự nhưng in tiến trình)
    for vi, vd in enumerate(vehicles_data):
        print(f"  🐜 Chạy ACS cho {vd['label']} ({len(vd['customers'])} KH)...",
              end='', flush=True)
        acs = SingleVehicleACS(vi, depot, vd['customers'], stas, ev, d)
        res = acs.run()
        vd['acs_obj'] = acs
        vd['result']  = res
        print(f" Xong! Dist={res['dist']:.2f}km  "
              f"Vi phạm={res['viol']}  Sạc={res['ncha']}")

    print_comparison(vehicles_data)

    print("  🖥  Mở animation so sánh lộ trình...")
    print("  Phím: SPACE=dừng  R=lại đầu  +/-=tốc độ  Q=thoát")
    print()

    run_animation(depot, custs, stas, vehicles_data, d)


if __name__ == '__main__':
    main()
