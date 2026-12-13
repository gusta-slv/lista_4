import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

## ================== ESCOLHA DO CASO ==================
arquivo = "resultados/resultado_expo_N50_Re1000.npz"     ## arquivo salvo pelo código principal

## ================== LEITURA DOS RESULTADOS ==================
dados = np.load(arquivo)
T_values = dados["T"]                        ## temperatura nos centros dos volumes, forma (N_x, N_y)
u_values = dados["u"]
v_values = dados["v"]
U        = float(dados["U"])
Re       = int(dados["Re"])
N_x      = int(dados["N_x"])
N_y      = int(dados["N_y"])
L_x      = float(dados["L_x"])
L_y      = float(dados["L_y"])
esquema  = str(dados["esquema"])
gama     = float(dados["gama"])
phi_CC_left  = float(dados["phi_CC_left"])     ## temperaturas das paredes (CC)
phi_CC_right = float(dados["phi_CC_right"])
phi_CC_bot   = float(dados["phi_CC_bot"])
phi_CC_top   = float(dados["phi_CC_top"])

dx = L_x/N_x
dy = L_y/N_y

## Posições: T fica nos centros; as faces delimitam cada volume
x_values = np.linspace(dx/2, L_x - dx/2, N_x)   ## centros em x
y_values = np.linspace(dy/2, L_y - dy/2, N_y)   ## centros em y
x_f = np.linspace(0, L_x, N_x + 1)              ## faces verticais
y_f = np.linspace(0, L_y, N_y + 1)              ## faces horizontais


## ================== MAPA DE TEMPERATURA ==================
## Cada volume pintado com a sua temperatura, isotermas por cima
## e setas da velocidade (média nos centros) para mostrar o transporte do calor
u_centro = 0.5 * (u_values[:-1, :] + u_values[1:, :])   ## u interpolado nos centros
v_centro = 0.5 * (v_values[:, :-1] + v_values[:, 1:])   ## v interpolado nos centros

fig, ax = plt.subplots(figsize=(8, 7))
mapa = ax.pcolormesh(x_f, y_f, T_values.T, cmap="inferno", shading="flat")
fig.colorbar(mapa, ax=ax, label="T")

X_c, Y_c = np.meshgrid(x_values, y_values, indexing="ij")
isotermas = ax.contour(X_c, Y_c, T_values, levels=10, colors="white", linewidths=0.7)
ax.clabel(isotermas, fontsize=7, fmt="%.2f")

passo = max(1, N_x // 10)                       ## no máximo ~10 x 10 setas
ax.quiver(X_c[::passo, ::passo], Y_c[::passo, ::passo],
          u_centro[::passo, ::passo]/U, v_centro[::passo, ::passo]/U,
          color="cyan", width=0.003)

ax.set_aspect("equal")
ax.set_xlim(0, L_x); ax.set_ylim(0, L_y)
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title(f"Temperatura - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
plt.savefig(f"resultados/{esquema}/temperatura_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")


## ================== TABELA DE TEMPERATURA ==================
## Linhas = y (de cima para baixo), colunas = x (centros dos volumes)
df_T = pd.DataFrame(T_values[:, ::-1].T,
                    index=[f"{y:.3f}" for y in y_values[::-1]],
                    columns=[f"{x:.3f}" for x in x_values])
df_T.index.name = "y \\ x"

print(f"\nTabela de T  (linhas: y | colunas: x dos centros) - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
print(df_T.round(3).to_string())
print("T mínima:", np.min(T_values), "| T máxima:", np.max(T_values))

df_T.round(3).to_csv(f"resultados/tabela_T_{esquema}_N{N_x}_Re{Re}.csv", sep=";", decimal=",")

## Plot da tabela (valores escritos só em malhas pequenas)
fig2, ax2 = plt.subplots(figsize=(9, 7))
im = ax2.imshow(df_T.values, cmap="inferno", aspect="auto")
ax2.set_xticks(range(N_x)); ax2.set_xticklabels(df_T.columns, rotation=90)
ax2.set_yticks(range(N_y)); ax2.set_yticklabels(df_T.index)
ax2.set_xlabel("x"); ax2.set_ylabel("y")
ax2.set_title(f"Tabela de T - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
if N_x <= 20:
    T_meio = 0.5 * (np.min(T_values) + np.max(T_values))
    for a in range(N_y):
        for b in range(N_x):
            cor = "black" if df_T.values[a, b] > T_meio else "white"   ## contraste com o fundo
            ax2.text(b, a, f"{df_T.values[a, b]:.3f}", ha="center", va="center", fontsize=7, color=cor)
fig2.colorbar(im, ax=ax2, label="T")
plt.savefig(f"resultados/{esquema}/tabela_T_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")


## ================== FLUXO DE CALOR POR CONDUÇÃO ==================
## q_cond = -Gamma * grad(T), calculado no centro de cada volume:
## dT/dx = (T_e - T_w)/dx, com T nas faces = média dos dois centros vizinhos
## e, nas faces de parede, T = temperatura prescrita da parede (CC)
dTdx = np.zeros((N_x, N_y))
dTdy = np.zeros((N_x, N_y))
for j in range(N_y):
    for i in range(N_x):
        if i == 0:                                   ## CC: parede esquerda
            T_w = phi_CC_left
        else:
            T_w = 0.5 * (T_values[i-1,j] + T_values[i,j])
        if i == N_x - 1:                             ## CC: parede direita
            T_e = phi_CC_right
        else:
            T_e = 0.5 * (T_values[i,j] + T_values[i+1,j])
        if j == 0:                                   ## CC: fundo
            T_s = phi_CC_bot
        else:
            T_s = 0.5 * (T_values[i,j-1] + T_values[i,j])
        if j == N_y - 1:                             ## CC: tampa
            T_n = phi_CC_top
        else:
            T_n = 0.5 * (T_values[i,j] + T_values[i,j+1])
        dTdx[i,j] = (T_e - T_w)/dx
        dTdy[i,j] = (T_n - T_s)/dy

q_cond_x = -gama * dTdx                              ## do quente para o frio
q_cond_y = -gama * dTdy
q_max = np.max(np.sqrt(q_cond_x**2 + q_cond_y**2))

fig3, ax3 = plt.subplots(figsize=(8, 7))
mapa3 = ax3.pcolormesh(x_f, y_f, T_values.T, cmap="inferno", shading="flat")
fig3.colorbar(mapa3, ax=ax3, label="T")
isotermas3 = ax3.contour(X_c, Y_c, T_values, levels=10, colors="white", linewidths=0.7)
ax3.clabel(isotermas3, fontsize=7, fmt="%.2f")
ax3.quiver(X_c[::passo, ::passo], Y_c[::passo, ::passo],
           q_cond_x[::passo, ::passo]/q_max, q_cond_y[::passo, ::passo]/q_max,
           color="lime", width=0.003)
ax3.set_aspect("equal")
ax3.set_xlim(0, L_x); ax3.set_ylim(0, L_y)
ax3.set_xlabel("x"); ax3.set_ylabel("y")
ax3.set_title(f"Condução de calor (-Gamma grad T) - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
plt.savefig(f"resultados/{esquema}/conducao_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")

plt.show()