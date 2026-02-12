import streamlit as st
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import pandas as pd
import time
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# ==========================================
# 1. 核心算法逻辑 (保留原有物理核心)
# ==========================================

class Parameters:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.x_j = np.linspace(0.2*self.L, 0.8*self.L, int(self.q))
        self.epsilon_real = 1e-40

def Field(x, p): 
    return 1 + p.delta0 * x * (x - p.L / 2) * (x - p.L)

def rhoA_func(x, p): return p.rhoA * Field(x, p)
def EI_func(x, p): return p.EI * Field(x, p)

def my_nonlinear_func(u, x, p):
    total_force = 0.0
    for j in range(len(p.x_j)):
        term1 = p.k_j1 * (u - p.d) * (np.tanh((u - p.d) / p.epsilon) + 1)
        term2 = p.k_j2 * (u + p.d) * (np.tanh((u + p.d) / p.epsilon) - 1)
        displacement_part = -0.5 * (term1 + term2)
        spatial_part = 0.5 * (np.tanh((x - p.x_j[j] + 0.5 * p.l_0)/p.epsilon) - np.tanh((x - p.x_j[j] - 0.5 * p.l_0)/p.epsilon))
        total_force += displacement_part * spatial_part
    return total_force

class AutoDiffNonlinear:
    def __init__(self, func, p, method='complex', epsilon=1e-20):
        self.func, self.p, self.method, self.epsilon = func, p, method, epsilon
    def __call__(self, u, x): return self.func(u, x, self.p)
    def derivative(self, u, x):
        eps = self.epsilon
        if self.method == 'complex':
            return np.imag(self.func(u + eps * 1j, x, self.p)) / eps
        return (self.func(u + eps, x, self.p) - self.func(u - eps, x, self.p)) / (2 * eps)

def solve_beam_fem(p, f_expression):
    L, nel, dt, t_total = p.L, p.nel, p.dt, p.t_total
    nnode = nel + 1
    ndof = nnode * 2
    times = np.linspace(0, t_total, int(t_total / dt) + 1)
    x_nodes = np.linspace(0, L, nnode)

    def get_f_val(x, t):
        try: return eval(f_expression, {"np": np, "x": x, "t": t, "L": L})
        except: return 0.0

    K, M, C = sp.lil_matrix((ndof, ndof)), sp.lil_matrix((ndof, ndof)), sp.lil_matrix((ndof, ndof))
    g_xi, g_w = np.array([0.069, 0.330, 0.670, 0.931]), np.array([0.174, 0.326, 0.326, 0.174])

    def h_N(xi, h): return np.array([1-3*xi**2+2*xi**3, h*(xi-2*xi**2+xi**3), 3*xi**2-2*xi**3, h*(-xi**2+xi**3)])
    def h_Bxx(xi, h): return np.array([-6+12*xi, h*(-4+6*xi), 6-12*xi, h*(-2+6*xi)]) / h**2

    for e in range(nel):
        idx = np.array([2*e, 2*e+1, 2*e+2, 2*e+3])
        h_e = x_nodes[e+1] - x_nodes[e]
        for xi, w in zip(g_xi, g_w):
            x = x_nodes[e] + xi * h_e
            Bxx, N = h_Bxx(xi, h_e).reshape(1,4), h_N(xi, h_e).reshape(1,4)
            K[np.ix_(idx, idx)] += w * EI_func(x, p) * (Bxx.T @ Bxx) * h_e
            M[np.ix_(idx, idx)] += w * rhoA_func(x, p) * (N.T @ N) * h_e
            C[np.ix_(idx, idx)] += w * p.c * (N.T @ N) * h_e

    K, M, C, b_dofs = K.tocsr(), M.tocsr(), C.tocsr(), [0, 2*nel]
    u, v = np.zeros(ndof), np.zeros(ndof)
    auto_nl = AutoDiffNonlinear(my_nonlinear_func, p)

    def assemble(t, u_c):
        F_e, F_n, K_n = np.zeros(ndof), np.zeros(ndof), sp.lil_matrix((ndof, ndof))
        for e in range(nel):
            idx, h_e = np.array([2*e, 2*e+1, 2*e+2, 2*e+3]), x_nodes[e+1] - x_nodes[e]
            for xi, w in zip(g_xi, g_w):
                N, x_g = h_N(xi, h_e), x_nodes[e] + xi * h_e
                u_gp = np.dot(N, u_c[idx])
                F_e[idx] += N * get_f_val(x_g, t) * w * h_e
                F_n[idx] += N * auto_nl(u_gp, x_g) * w * h_e
                dg = auto_nl.derivative(u_gp, x_g)
                K_n[np.ix_(idx, idx)] += np.outer(N, N) * dg * w * h_e
        for d in b_dofs: F_e[d]=F_n[d]=0; K_n[d,:]=K_n[:,d]=0; K_n[d,d]=1
        return F_e, F_n, K_n.tocsr()

    # Initial Accel
    fe0, fn0, _ = assemble(0.0, u)
    M_i = M.tolil()
    for d in b_dofs: M_i[d,:]=M_i[:,d]=0; M_i[d,d]=1
    a = spla.spsolve(M_i.tocsr(), (fe0+fn0) - C.dot(v) - K.dot(u))

    u_h = np.zeros((len(times), ndof))
    u_h[0,:] = u
    for i in range(1, len(times)):
        t_c = i * dt
        up, vp = u + dt*v + (0.5-p.beta)*dt**2*a, v + (1-p.gamma)*dt*a
        un, an = up.copy(), a.copy()
        for _ in range(p.max_iter):
            fe, fn, kn = assemble(t_c, un)
            R = (fe+fn) - (K.dot(un) + C.dot(vp + p.gamma*dt*an) + M.dot(an))
            Me = M + p.gamma*dt*C + p.beta*dt**2*(K + kn)
            Me = Me.tolil()
            for d in b_dofs: Me[d,:]=Me[:,d]=0; Me[d,d]=1; R[d]=0
            da = spla.spsolve(Me.tocsr(), R)
            an += da; un = up + p.beta*dt**2*an
            if np.linalg.norm(da) < p.tol: break
        v, u, a = vp + p.gamma*dt*an, un, an
        u_h[i,:] = u
    return x_nodes, u_h, times

# ==========================================
# 4. Streamlit UI 布局
# ==========================================

st.set_page_config(page_title="Nonlinear Beam Lab", layout="wide")

# 初始化数据
if "sim_data" not in st.session_state:
    st.session_state.sim_data = None

# --- 第一栏：参数设置 (左) ---
with st.sidebar:
    st.header("🔬 物理与数学建模")
    with st.expander("载荷与几何", expanded=True):
        f_expr = st.text_input("外力 f(x, t, L)", "5*(np.cos((2*np.pi/L)*x)+1)")
        L_v = st.slider("梁长 L", 0.5, 5.0, 0.0)
        EI_v = st.number_input("刚度 EI", 0.0)
        rhoA_v = st.number_input("质量 rhoA", 0.0)
        c_v = st.number_input("阻尼 c", 0.0)
    
    with st.expander("非线性特性"):
        q_v = st.number_input("非线性点 q", 1, 10, 3)
        d_v = st.slider("间隙 d", 0.0, 2.0, 0.2)
        kj_v = st.number_input("刚度 kj", 0.0)
        
    with st.expander("数值计算"):
        nel_v = st.number_input("单元数 nel", 20, 100, 40)
        t_v = st.number_input("时长 T", 0.5, 10.0, 1.0)
        dt_v = st.number_input("步长 dt", 0.0001, 0.1, 0.01, format="%.3f")

    if st.button("🚀 运行仿真计算", use_container_width=True, type="primary"):
        p = Parameters(L=L_v, EI=EI_v, rhoA=rhoA_v, c=c_v, delta0=0, q=q_v, d=d_v, 
                       l_0=0.05, k_j1=kj_v, k_j2=kj_v, epsilon=1e-6,
                       nel=nel_v, dt=dt_v, t_total=t_v, beta=0.25, gamma=0.5, max_iter=30, tol=1e-6,
                       diff_method='complex', diff_epsilon=1e-20)
        with st.spinner("计算中..."):
            x_n, u_h, t_s = solve_beam_fem(p, f_expr)
            st.session_state.sim_data = (x_n, u_h, t_s)

# --- 主界面布局 ---
col_main, col_ctrl = st.columns([2.5, 1])

if st.session_state.sim_data:
    x_n, u_h, t_s = st.session_state.sim_data
    disp = u_h[:, ::2]

    # --- 第二栏：动画展示 (中) ---
    with col_main:
        st.subheader("🎬 实时振动响应")
        ani_p = st.empty()
        
        # 导出 CSV
        df = pd.DataFrame(disp, columns=[f"x_{i:.2f}" for i in x_n])
        df.insert(0, "Time", t_s)
        st.download_button("📥 下载 CSV 数据", df.to_csv(index=False), "beam_data.csv")

    # --- 第三栏：动画控制与分析 (右) ---
    with col_ctrl:
        st.header("🎮 表现控制")
        
        with st.container(border=True):
            st.write("**动画参数调节**")
            auto_play = st.toggle("播放动画", True)
            play_speed = st.slider("播放跳帧 (表现动画快慢)", 1, 10, 2)
            y_scale = st.slider("Y轴缩放 (表现振幅可见度)", 0.1, 5.0, 1.0)
            line_color = st.color_picker("曲线颜色", "#1f77b4")
            show_points = st.checkbox("标注非线性点", True)

        st.divider()
        
        st.write("**相图分析 (梁中点)**")
        mid_idx = len(x_n) // 2
        u_mid = disp[:, mid_idx]
        v_mid = np.gradient(u_mid, dt_v)
        
        fig_phase, ax_phase = plt.subplots(figsize=(4, 4))
        ax_phase.plot(u_mid, v_mid, color='red', lw=0.8)
        ax_phase.set_xlabel("Disp")
        ax_phase.set_ylabel("Vel")
        ax_phase.grid(True, alpha=0.3)
        st.pyplot(fig_phase)

    # 执行动画循环
    if auto_play:
        y_max_global = np.max(np.abs(disp)) * 1.2 / y_scale
        for i in range(0, len(t_s), play_speed):
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(x_n, disp[i, :], color=line_color, lw=2.5)
            if show_points:
                # 标记非线性点位置
                xj_pos = np.linspace(0.2*L_v, 0.8*L_v, int(q_v))
                ax.scatter(xj_pos, np.interp(xj_pos, x_n, disp[i,:]), color='orange', zorder=3)
            
            ax.set_ylim(-y_max_global, y_max_global)
            ax.set_title(f"Time: {t_s[i]:.3f}s")
            ax.grid(True, alpha=0.2)
            ani_p.pyplot(fig)
            plt.close(fig)
            if not auto_play: break
    else:
        # 手动预览模式
        frame = st.slider("手动拖动时间帧", 0, len(t_s)-1, 0)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x_n, disp[frame, :], color=line_color, lw=2.5)
        ax.set_ylim(-np.max(np.abs(disp)), np.max(np.abs(disp)))
        ax.grid(True, alpha=0.2)
        ani_p.pyplot(fig)
        plt.close(fig)

else:
    with col_main:
        st.info("👈 请配置左侧参数并点击‘运行仿真’以生成结果。")