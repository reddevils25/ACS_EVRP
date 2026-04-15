

import math, random, sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════
#  THAM SỐ MẶC ĐỊNH
# ══════════════════════════════════════════════
DEFAULT = dict(
    seed        = 42,
    n_customers = 10,
    n_stations  = 6,
    battery_kwh = 28.2,
    mass_kg     = 9000,
    speed_kmh   = 30.0,
    soc_min     = 20.0,
    soc_max     = 80.0,
    n_ants      = 25,
    n_iter      = 60,
    rho         = 0.5,
    phi         = 0.1,
    area        = 10.0,
    anim_delay  = 60,   # ms/frame — nhỏ = nhanh hơn
)

# ══════════════════════════════════════════════
#  DỮ LIỆU
# ══════════════════════════════════════════════
class Customer:
    def __init__(self, id, x, y, tw_s, tw_e, svc, dem):
        self.id=id; self.x=x; self.y=y
        self.tw_start=tw_s; self.tw_end=tw_e
        self.service_time=svc; self.demand=dem

class Station:
    def __init__(self, id, x, y, kw, stype):
        self.id=id; self.x=x; self.y=y
        self.power_kw=kw; self.station_type=stype

class EV:
    def __init__(self, d):
        self.bat=d['battery_kwh']; self.mass=d['mass_kg']
        self.spd=d['speed_kmh'];   self.smin=d['soc_min']
        self.smax=d['soc_max']
        self.drag=4.9; self.cr=0.012; self.eff=0.90
        self.rho_air=1.225; self.g=9.81
        # ① Cache hằng số vật lý — tránh tính lại mỗi lần gọi
        v = self.spd / 3.6
        self._P = v * (self.mass*self.g*self.cr + 0.5*self.rho_air*v**2*self.drag)
        self._v = v

    def kwh(self, dist):
        if dist <= 0: return 0.0
        return max(self._P * (dist*1000/self._v) * self.eff / 3_600_000, 0.0)

    # ① Vectorized: tính kWh cho toàn bộ ma trận khoảng cách cùng lúc
    def kwh_arr(self, dist_arr):
        out = np.where(dist_arr > 0,
                       self._P * (dist_arr*1000/self._v) * self.eff / 3_600_000,
                       0.0)
        return np.maximum(out, 0.0)

    def charge_min(self, soc_now, power_kw):
        needed = (self.smax - soc_now) / 100 * self.bat
        return max(needed / power_kw * 60, 0.0) if power_kw > 0 else 0.0


def gen_data(d):
    random.seed(d['seed']); np.random.seed(d['seed'])
    area = d['area']; depot = (area/2, area/2)
    custs = []
    for i in range(d['n_customers']):
        x, y = random.uniform(.5, area-.5), random.uniform(.5, area-.5)
        tw_s = random.uniform(60, 480)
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
        sty  = 'slow' if pw<=7.4 else ('medium' if pw<=22 else 'fast')
        stas.append(Station(i+1, x, y, pw, sty))
    return depot, custs, stas


# ══════════════════════════════════════════════
#  PHEROMONE ĐỘNG
# ══════════════════════════════════════════════
def f_soc(s):
    return 0.001 if s >= 80 else min(10 / max(s**3, 1e-9), 200)

def dyn_ph(soc, dist_s, time_r, pw):
    g = 1 / max(dist_s, 0.01)
    L = (pw - 3.8) / (300 - 3.8)
    h = L if time_r <= 0.33 else (1-L if time_r > 0.66 else max(.5-L, 0))
    return 3 * f_soc(soc) * g * h


# ══════════════════════════════════════════════
#  THUẬT TOÁN ACS  — ① TỐI ƯU NUMPY
# ══════════════════════════════════════════════
class ACS:
    def __init__(self, depot, custs, stas, ev, d):
        self.depot=depot; self.C=custs; self.S=stas; self.ev=ev
        self.nc=len(custs); self.ns=len(stas)
        self.nn=1+self.nc+self.ns
        self.na=d['n_ants']; self.ni=d['n_iter']
        self.rho=d['rho']; self.phi=d['phi']
        self._build_coords()
        self._build_D()        # ① vectorized — O(n²) một lần duy nhất
        self._build_eta()
        self._build_kwh()      # ① ma trận kWh tính trước
        self.tau0 = 1 / (self.nn * max(float(np.mean(self.D[self.D>0])), 1e-6))
        self.tau  = np.full((self.nn, self.nn), self.tau0)
        self.best = None; self.history = []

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
        self.KWH = self.ev.kwh_arr(self.D)  # ① tính 1 lần, dùng mãi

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
        route=[0]; soc=100.0; t=0.0; viol=0; cur=0
        soc_h=[100.0]; t_h=[0.0]
        battery_events = []  # ③ danh sách sự kiện pin nguy hiểm

        for ci in range(self.nc):
            nid = ci+1; cus = self.C[ci]
            need_pct = self.KWH[cur, nid] / self.ev.bat * 100  # ① dùng ma trận cache

            if soc - need_pct < self.ev.smin:
                si = self._pick_sta(cur, soc, t, cus)
                if si is not None:
                    sn  = si + self.nc + 1; sta = self.S[si]
                    soc -= self.KWH[cur, sn] / self.ev.bat * 100
                    # ③ ghi nhận nếu pin xuống dưới ngưỡng trước khi đến trạm
                    if soc < self.ev.smin:
                        battery_events.append(dict(
                            node=sn, soc=round(soc, 1), t=round(t, 1),
                            msg=(f'⚠ Pin {soc:.1f}% < ngưỡng {self.ev.smin}% '
                                 f'khi di chuyển đến Trạm {si+1}')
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
                # ④ ghi nhận vi phạm TW
                battery_events.append(dict(
                    node=nid, soc=round(soc, 1), t=round(t, 1),
                    msg=(f'❌ VI PHẠM TW: KH{cus.id} đến lúc {t:.0f}ph, '
                         f'cửa sổ {cus.tw_start:.0f}–{cus.tw_end:.0f}ph')
                ))
            t += cus.service_time
            route.append(nid); cur = nid
            soc_h.append(soc); t_h.append(t)

        soc = max(soc - self.KWH[cur, 0] / self.ev.bat * 100, 0.0)
        t  += self.D[cur, 0] / self.ev.spd * 60
        route.append(0); soc_h.append(soc); t_h.append(t)
        dist = float(sum(self.D[route[i], route[i+1]] for i in range(len(route)-1)))
        return dict(route=route, soc_h=soc_h, t_h=t_h, viol=viol,
                    dist=dist, time=t,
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
        print("\n  Đang chạy ACS (numpy vectorized)", end='', flush=True)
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
            if (it+1) % 10 == 0: print('.', end='', flush=True)
        print(f"  Xong! Cost={bc:.2f}  Vi phạm={bv}  Sạc={self.best['ncha']}")
        return self.best


# ══════════════════════════════════════════════
#  XÂY DỰNG ĐƯỜNG ĐI MỊN  — ② SMOOTH EASING
# ══════════════════════════════════════════════
def build_path(route, coord_fn, steps_per_seg=50):
    path_x, path_y, seg_info = [], [], []
    for i in range(len(route)-1):
        x0, y0 = coord_fn(route[i])
        x1, y1 = coord_fn(route[i+1])
        start   = len(path_x)
        # ② numpy linspace + smoothstep easing
        tt  = np.linspace(0, 1, steps_per_seg, endpoint=False)
        t2  = tt*tt*(3 - 2*tt)   # smoothstep: không giật ở đầu/cuối đoạn
        path_x.extend((x0 + (x1-x0)*t2).tolist())
        path_y.extend((y0 + (y1-y0)*t2).tolist())
        seg_info.append((start, len(path_x)-1, route[i+1]))
    path_x.append(coord_fn(route[-1])[0])
    path_y.append(coord_fn(route[-1])[1])
    return path_x, path_y, seg_info


# ══════════════════════════════════════════════
#  ANIMATION CHÍNH
# ══════════════════════════════════════════════
def run_animation(depot, custs, stas, result, acs_obj, d):
    route   = result['route']
    soc_h   = result['soc_h']
    t_h     = result['t_h']
    history = acs_obj.history
    bat_evs = result.get('battery_events', [])

    # ── Màu sắc ──
    BG='#0d1117'; PAN='#161b22'; TX='#e6edf3'
    ACC='#58a6ff'; GRN='#3fb950'; RED='#f85149'
    YEL='#d29922'; ORA='#f0883e'

    STEPS = 50
    path_x, path_y, seg_info = build_path(route, acs_obj.coord, STEPS)
    total_frames = len(path_x)

    # Nội suy SOC / time theo frame — ② numpy linspace mượt hơn
    frame_soc, frame_t, frame_node_idx = [], [], []
    for seg_i, (f0, f1, nid) in enumerate(seg_info):
        s0 = soc_h[min(seg_i,   len(soc_h)-1)]
        s1 = soc_h[min(seg_i+1, len(soc_h)-1)]
        t0 = t_h  [min(seg_i,   len(t_h)-1)]
        t1 = t_h  [min(seg_i+1, len(t_h)-1)]
        frame_soc.extend(np.linspace(s0, s1, STEPS).tolist())
        frame_t  .extend(np.linspace(t0, t1, STEPS).tolist())
        frame_node_idx.extend([seg_i]*STEPS)
    frame_soc.append(soc_h[-1]); frame_t.append(t_h[-1])
    frame_node_idx.append(len(route)-2)

    # ④ Xác định khách hàng vi phạm TW
    tw_violations = {}
    for n in route:
        if acs_obj.is_cus(n):
            c   = custs[n-1]
            idx = next(i for i, nd in enumerate(route) if nd==n)
            ti  = t_h[min(idx, len(t_h)-1)]
            tw_violations[n] = (ti > c.tw_end)

    viol_total = sum(1 for v in tw_violations.values() if v)

    # ── Figure ──
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.canvas.manager.set_window_title('ACS EV Routing — Phiên Bản Tối Ưu')
    gs  = GridSpec(3, 2, figure=fig, left=0.05, right=0.97,
                   top=0.93, bottom=0.06, hspace=0.52, wspace=0.32)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_soc = fig.add_subplot(gs[0, 1])
    ax_acs = fig.add_subplot(gs[1, 1])
    ax_tw  = fig.add_subplot(gs[2, 1])

    for ax in [ax_map, ax_soc, ax_acs, ax_tw]:
        ax.set_facecolor(PAN)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.tick_params(colors=TX, labelsize=8)

    # ══ BẢN ĐỒ ══
    ax_map.set_title('🚗  Xe Điện Giao Hàng  [SPACE=dừng  R=lại  +/-=tốc độ  Q=thoát]',
                     color=TX, fontsize=10, fontweight='bold', pad=8)
    ax_map.set_xlim(-0.3, d['area']+0.3)
    ax_map.set_ylim(-0.3, d['area']+0.3)
    ax_map.set_xlabel('X (km)', color=TX, fontsize=9)
    ax_map.set_ylabel('Y (km)', color=TX, fontsize=9)
    ax_map.grid(True, color='#21262d', lw=0.6, alpha=0.7)

    # Nền lộ trình
    rx = [acs_obj.coord(n)[0] for n in route]
    ry = [acs_obj.coord(n)[1] for n in route]
    ax_map.plot(rx, ry, '--', color='#30363d', lw=1, zorder=1)

    # Depot
    ax_map.scatter(*depot, s=320, c=YEL, marker='*', zorder=6,
                   edgecolors='white', lw=1.5)
    ax_map.annotate('🏭 DEPOT', depot, xytext=(6, 6),
                    textcoords='offset points', color=YEL,
                    fontsize=9, fontweight='bold')

    # Khách hàng — ④ vi phạm TW thì đỏ + nhãn ❌
    for c in custs:
        n   = c.id
        col = RED if tw_violations.get(n, False) else ACC
        ax_map.scatter(c.x, c.y, s=100, c=col, marker='o', zorder=5,
                       edgecolors='white', lw=0.9)
        suffix = ' ❌' if tw_violations.get(n, False) else ''
        ax_map.annotate(f'KH{c.id}{suffix}', (c.x, c.y),
                        xytext=(4, 4), textcoords='offset points',
                        color=col, fontsize=7, fontweight='bold')

    # Trạm sạc
    for s in stas:
        col = GRN if s.station_type=='fast' else (YEL if s.station_type=='medium' else ORA)
        ax_map.scatter(s.x, s.y, s=160, c=col, marker='^', zorder=5,
                       edgecolors='white', lw=0.9)
        ax_map.annotate(f'⚡{s.power_kw:.0f}kW', (s.x, s.y),
                        xytext=(4, -14), textcoords='offset points',
                        color=col, fontsize=7)

    # ④ Legend: thêm mục vi phạm TW
    ax_map.legend(handles=[
        mpatches.Patch(color=YEL, label='Depot'),
        mpatches.Patch(color=ACC, label='Khách hàng (đúng giờ)'),
        mpatches.Patch(color=RED, label='Khách hàng (vi phạm TW ❌)'),
        mpatches.Patch(color=GRN, label='Trạm sạc nhanh (50kW)'),
        mpatches.Patch(color=YEL, label='Trạm sạc vừa (22kW)'),
        mpatches.Patch(color=ORA, label='Trạm sạc chậm (7.4kW)'),
    ], loc='upper left', facecolor=PAN, edgecolor='#30363d',
       labelcolor=TX, fontsize=7.5)

    # ── Đối tượng động ──
    car_dot,    = ax_map.plot([], [], 'o', ms=15, c=GRN,
                               mec='white', mew=2.2, zorder=10)
    trail_line, = ax_map.plot([], [], '-', lw=2.5, c=GRN, alpha=0.75, zorder=9,
                               solid_capstyle='round')
    car_label   = ax_map.text(0, 0, '🚗', fontsize=13, ha='center',
                               va='center', zorder=11, color='white')
    info_box    = ax_map.text(0.02, 0.97, '', transform=ax_map.transAxes,
                               va='top', ha='left', color=TX, fontsize=9,
                               bbox=dict(boxstyle='round,pad=0.4',
                                         facecolor='#21262d',
                                         edgecolor=ACC, alpha=0.92),
                               zorder=12)
    # ③ Cảnh báo pin nhấp nháy
    warn_text   = ax_map.text(0.5, 0.06, '', transform=ax_map.transAxes,
                               ha='center', fontsize=13, fontweight='bold',
                               color='white',
                               bbox=dict(boxstyle='round,pad=0.5',
                                         facecolor=RED, edgecolor='white',
                                         alpha=0),
                               zorder=13)
    # Vòng tròn đích
    target_ring, = ax_map.plot([], [], 'o', ms=24, c='none',
                                mec=GRN, mew=2.5, zorder=8, alpha=0)

    # ══ SOC PANEL ══
    ax_soc.set_title('🔋 Pin (SOC) Theo Thời Gian Thực', color=TX,
                      fontsize=9, fontweight='bold', pad=5)
    ax_soc.set_xlim(0, total_frames)
    ax_soc.set_ylim(0, 105)
    ax_soc.set_ylabel('SOC (%)', color=TX, fontsize=8)
    ax_soc.axhline(20, color=RED,  ls='--', lw=1.3, alpha=0.8, label='Min 20%')
    ax_soc.axhline(80, color=ACC,  ls='--', lw=1.3, alpha=0.8, label='Max sạc 80%')
    # ③ Vùng nguy hiểm tô đỏ nhạt
    ax_soc.axhspan(0, 20, color=RED, alpha=0.08, label='Vùng nguy hiểm')
    ax_soc.legend(facecolor=PAN, edgecolor='#30363d', labelcolor=TX, fontsize=7)
    soc_line,  = ax_soc.plot([], [], lw=2.2, c=GRN)
    soc_fill_h = [None]

    # ══ ACS CONVERGENCE PANEL ══
    ax_acs.set_title('📈 Hội Tụ ACS', color=TX, fontsize=9, fontweight='bold', pad=5)
    its   = [h['it']   for h in history]
    costs = [h['cost'] for h in history]
    viols = [h['viol'] for h in history]
    ax_acs.plot(its, costs, color=ACC, lw=1.8, label='Chi phí')
    ax_acst = ax_acs.twinx()
    ax_acst.plot(its, viols, color=RED, lw=1.4, ls='--', label='Vi phạm')
    ax_acs.set_xlabel('Vòng lặp', color=TX, fontsize=8)
    ax_acs.set_ylabel('Chi phí', color=ACC, fontsize=8)
    ax_acst.set_ylabel('Vi phạm', color=RED, fontsize=8)
    ax_acst.tick_params(colors=RED, labelsize=7)
    for ax_ in [ax_acs, ax_acst]:
        ax_.set_facecolor(PAN)
        for sp in ax_.spines.values(): sp.set_edgecolor('#30363d')
    acs_vline = ax_acs.axvline(0, color=YEL, lw=1.5, alpha=0.75)

    # ══ TIME WINDOW PANEL ══
    ax_tw.set_title('⏰ Time Windows', color=TX, fontsize=9, fontweight='bold', pad=5)
    for c in custs:
        n = c.id
        if tw_violations.get(n, False):
            # ④ Thanh TW đỏ + nhãn "⚠ TRỄ!"
            ax_tw.barh(c.id, c.tw_end - c.tw_start, left=c.tw_start,
                       height=0.55, alpha=0.55, color=RED,
                       edgecolor=RED, lw=1.2)
            ax_tw.text(c.tw_end + 3, c.id, '⚠ TRỄ!',
                       color=RED, fontsize=7.5, va='center', fontweight='bold')
        else:
            ax_tw.barh(c.id, c.tw_end - c.tw_start, left=c.tw_start,
                       height=0.55, alpha=0.22, color=ACC,
                       edgecolor=ACC, lw=0.7)

    # Chấm thời gian đến + nhãn phút
    tw_dots = {}
    for n in route:
        if acs_obj.is_cus(n) and n not in tw_dots:
            c   = custs[n-1]
            idx = next(i for i, nd in enumerate(route) if nd==n)
            ti  = t_h[min(idx, len(t_h)-1)]
            ok  = not tw_violations.get(n, False)
            dot, = ax_tw.plot([], [], 'o', ms=8,
                              color=GRN if ok else RED,
                              markeredgecolor='white',
                              markeredgewidth=0.9, zorder=5)
            albl = ax_tw.text(0, 0, '', color=TX, fontsize=6.5, va='bottom')
            tw_dots[n] = (dot, ti, c.id, ok, albl)

    ax_tw.set_xlabel('Thời gian (phút)', color=TX, fontsize=8)
    ax_tw.set_ylabel('ID KH', color=TX, fontsize=8)
    tw_vline = ax_tw.axvline(0, color=YEL, lw=1.2, alpha=0.75)

    # Tiêu đề tổng — ④ đỏ nếu có vi phạm
    title_color = RED if viol_total > 0 else TX
    fig.suptitle(
        f"ACS EV Routing [TỐI ƯU]  ·  {len(custs)} khách hàng  ·  "
        f"{result['ncha']} lần sạc  ·  {result['dist']:.1f} km  ·  "
        f"Vi phạm TW: {result['viol']}",
        color=title_color, fontsize=11, fontweight='bold')

    # ══ ANIMATION STATE ══
    state      = dict(paused=False, frame=0, delay=d['anim_delay'])
    trail_xs   = []; trail_ys = []
    soc_xs_lst = []; soc_ys_lst = []

    def init():
        car_dot.set_data([], [])
        trail_line.set_data([], [])
        soc_line.set_data([], [])
        car_label.set_position((0, 0))
        target_ring.set_data([], [])
        target_ring.set_alpha(0)
        warn_text.set_text('')
        warn_text.get_bbox_patch().set_alpha(0)
        for dot, _, _, _, albl in tw_dots.values():
            dot.set_data([], []); albl.set_text('')

    def update(frame_arg):
        if state['paused']: return

        f = state['frame']
        if f >= total_frames:
            # Tự lặp lại từ đầu
            state['frame'] = 0
            trail_xs.clear(); trail_ys.clear()
            soc_xs_lst.clear(); soc_ys_lst.clear()
            if soc_fill_h[0]:
                try: soc_fill_h[0].remove()
                except: pass
                soc_fill_h[0] = None
            for dot, _, _, _, albl in tw_dots.values():
                dot.set_data([], []); albl.set_text('')
            return

        cx      = float(path_x[f]); cy = float(path_y[f])
        cur_soc = float(frame_soc[min(f, len(frame_soc)-1)])
        cur_t   = float(frame_t  [min(f, len(frame_t)-1)])
        cur_ni  = frame_node_idx [min(f, len(frame_node_idx)-1)]

        # ② Màu xe + trail đổi theo SOC
        car_color = GRN if cur_soc > 50 else (YEL if cur_soc > 20 else RED)
        car_dot.set_color(car_color)
        car_dot.set_data([cx], [cy])
        car_label.set_position((cx, cy))

        trail_xs.append(cx); trail_ys.append(cy)
        if len(trail_xs) > 80: del trail_xs[0]; del trail_ys[0]
        trail_line.set_data(trail_xs, trail_ys)
        trail_line.set_color(car_color)  # ② trail cùng màu xe

        # Vòng tròn đích — ④ đỏ nếu điểm đến vi phạm TW
        nxt = min(cur_ni+1, len(route)-1)
        tx, ty = acs_obj.coord(route[nxt])
        target_ring.set_data([tx], [ty])
        target_ring.set_alpha(0.35 + 0.35*math.sin(f*0.25))
        ring_col = RED if tw_violations.get(route[nxt], False) else GRN
        target_ring.set_markeredgecolor(ring_col)

        # ③ Cảnh báo pin nhấp nháy khi SOC < 20%
        if cur_soc < 20:
            blink = math.sin(f * 0.5) > 0
            warn_text.set_text('⚠️  PIN NGUY HIỂM!  ⚠️' if blink else '')
            warn_text.get_bbox_patch().set_alpha(0.88 if blink else 0)
        else:
            warn_text.set_text('')
            warn_text.get_bbox_patch().set_alpha(0)

        # SOC panel — ② màu fill đổi theo mức pin
        soc_xs_lst.append(f); soc_ys_lst.append(cur_soc)
        soc_line.set_data(soc_xs_lst, soc_ys_lst)
        soc_line.set_color(car_color)
        if soc_fill_h[0]:
            try: soc_fill_h[0].remove()
            except: pass
        soc_fill_h[0] = ax_soc.fill_between(
            soc_xs_lst, soc_ys_lst, alpha=0.14, color=car_color)

        # ACS progress vline
        prog = (f/total_frames)*max(its) if its else 0
        acs_vline.set_xdata([prog, prog])

        # TW vline
        tw_vline.set_xdata([cur_t, cur_t])

        # Hiện chấm TW + nhãn khi xe đến điểm đó
        for n, (dot, ti, cid, ok, albl) in tw_dots.items():
            idx = route.index(n)
            if f >= idx * STEPS:
                dot.set_data([ti], [cid])
                albl.set_position((ti+3, cid+0.18))
                albl.set_text(f'{ti:.0f}ph')

        # Info box — ④ hiện vi phạm rõ ràng
        node_now = route[min(cur_ni, len(route)-1)]
        if node_now == 0:
            loc = '🏭 Depot'
        elif acs_obj.is_cus(node_now):
            c   = custs[node_now-1]
            vio = '  ❌ VI PHẠM TW!' if tw_violations.get(node_now, False) else '  ✅'
            loc = f'🏠 KH-{c.id}{vio}'
        else:
            si  = node_now - 1 - acs_obj.nc
            loc = f'⚡ Trạm-{stas[si].id} ({stas[si].power_kw:.0f}kW)'

        bar  = '█'*int(cur_soc/10) + '░'*(10-int(cur_soc/10))
        warn = ('  ⚠️ NGUY HIỂM!' if cur_soc < 20
                else ('  ⚡ Đang sạc' if acs_obj.is_sta(node_now) else ''))
        info_box.set_text(
            f"📍 {loc}\n"
            f"🔋 {bar} {cur_soc:.1f}%{warn}\n"
            f"⏱  {cur_t:.0f} phút\n"
            f"📏 Bước {f}/{total_frames}"
        )
        # ④ Viền info box đỏ khi có sự cố
        edge_col = (RED if (cur_soc < 20 or tw_violations.get(node_now, False))
                    else ACC)
        info_box.get_bbox_patch().set_edgecolor(edge_col)

        state['frame'] += 1

    # ── Phím tắt ──
    def on_key(event):
        if event.key == ' ':
            state['paused'] = not state['paused']
            tag = '⏸ ĐÃ DỪNG' if state['paused'] else '▶ ĐANG CHẠY'
            fig.canvas.manager.set_window_title(f'ACS EV Routing — {tag}')
        elif event.key in ('r', 'R'):
            state['frame'] = 0
            trail_xs.clear(); trail_ys.clear()
            soc_xs_lst.clear(); soc_ys_lst.clear()
            state['paused'] = False
            for _, (dot, _, _, _, albl) in tw_dots.items():
                dot.set_data([], []); albl.set_text('')
        elif event.key in ('+', '='):
            state['delay'] = max(20, state['delay'] - 10)
            ani.event_source.interval = state['delay']
            print(f"  ⚡ Tốc độ: {state['delay']}ms/frame")
        elif event.key == '-':
            state['delay'] = min(500, state['delay'] + 10)
            ani.event_source.interval = state['delay']
            print(f"  🐢 Tốc độ: {state['delay']}ms/frame")
        elif event.key in ('q', 'Q', 'escape'):
            plt.close('all'); sys.exit(0)

    fig.canvas.mpl_connect('key_press_event', on_key)

    ani = animation.FuncAnimation(
        fig, update, init_func=init,
        frames=total_frames + 30,
        interval=d['anim_delay'],
        blit=False,
        repeat=True,
        cache_frame_data=False  # ② tiết kiệm RAM
    )

    print("\n" + "═"*62)
    print("  🎮 CỬA SỔ ANIMATION ĐÃ MỞ ")
    print("  Phím tắt:")
    print("    SPACE    →  Tạm dừng / Tiếp tục")
    print("    R        →  Chạy lại từ đầu")
    print("    + / -    →  Tăng / Giảm tốc độ animation")
    print("    Q / ESC  →  Thoát")
    print("  Màu xe & trail:")
    print("    🟢 Xanh  = Pin > 50%  (an toàn)")
    print("    🟡 Vàng  = Pin 20–50% (cần chú ý)")
    print("    🔴 Đỏ    = Pin < 20%  → ⚠️ NHẤP NHÁY CẢNH BÁO")
    print("  Vòng tròn đích:")
    print("    🟢 Xanh  = điểm đến đúng giờ")
    print("    🔴 Đỏ    = điểm đến SẼ VI PHẠM Time Window!")
    if viol_total > 0:
        print(f"\n  ⚠️  CÓ {viol_total} VI PHẠM TIME WINDOW!")
        print("      → KH vi phạm: chấm đỏ trên bản đồ + thanh đỏ trong TW panel")
    bat_only = [e for e in bat_evs if '⚠' in e['msg']]
    if bat_only:
        print(f"\n  🔋 CÓ {len(bat_only)} SỰ KIỆN PIN NGUY HIỂM:")
        for ev in bat_only:
            print(f"      {ev['msg']}")
    print("═"*62)

    plt.show()


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════
def main():
    print("ACS EV ROUTING")
    print(f"\n  Cấu hình: seed={DEFAULT['seed']}  "
          f"KH={DEFAULT['n_customers']}  Trạm={DEFAULT['n_stations']}")
    print(f"  Pin={DEFAULT['battery_kwh']}kWh  "
          f"Tốc độ={DEFAULT['speed_kmh']}km/h  "
          f"SOCmin={DEFAULT['soc_min']}%")
    print(f"  Kiến={DEFAULT['n_ants']}  Vòng lặp={DEFAULT['n_iter']}")

    depot, custs, stas = gen_data(DEFAULT)
    ev      = EV(DEFAULT)
    acs_obj = ACS(depot, custs, stas, ev, DEFAULT)
    result  = acs_obj.run()

    print(f"\n  ✅ Lộ trình tốt nhất:")
    print(f"     Khoảng cách  : {result['dist']:.2f} km")
    print(f"     Thời gian    : {result['time']:.1f} phút")
    print(f"     Số lần sạc   : {result['ncha']}")
    print(f"     Vi phạm TW   : {result['viol']}")
    bat_only = [e for e in result.get('battery_events', []) if '⚠' in e['msg']]
    if bat_only:
        print(f"     Pin nguy hiểm: {len(bat_only)} lần")

    run_animation(depot, custs, stas, result, acs_obj, DEFAULT)

if __name__ == '__main__':
    main()
