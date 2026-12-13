import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

## ================== ESCOLHA DO CASO ==================
arquivo = "resultados/resultado_expo_N50_Re1000.npz"     ## arquivo salvo pelo código principal

## ================== LEITURA DOS RESULTADOS ==================
dados = np.load(arquivo)
u_values = dados["u"]
v_values = dados["v"]
p_values = dados["p"]
U        = float(dados["U"])
Re       = int(dados["Re"])
N_x      = int(dados["N_x"])
N_y      = int(dados["N_y"])
L_x      = float(dados["L_x"])
L_y      = float(dados["L_y"])
u_CC_top = float(dados["u_CC_top"])
esquema  = str(dados["esquema"])

dx = L_x/N_x
dy = L_y/N_y

## Posições na malha desencontrada
x_values = np.linspace(dx/2, L_x - dx/2, N_x)   ## centros (x de v, x de p)
y_values = np.linspace(dy/2, L_y - dy/2, N_y)   ## centros (y de u, y de p)
x_u = np.linspace(0, L_x, N_x + 1)              ## faces verticais (x de u)
y_v = np.linspace(0, L_y, N_y + 1)              ## faces horizontais (y de v)


## ================== GRID DE VELOCIDADES ==================
escala = 1/(0.8*dx)                             ## seta de u = U ocupa 80% de um volume

fig, ax = plt.subplots(figsize=(8, 8))

# linhas da malha (faces dos volumes de pressão)
for xf in x_u:
    ax.plot([xf, xf], [0, L_y], color="0.8", lw=0.6)
for yf in y_v:
    ax.plot([0, L_x], [yf, yf], color="0.8", lw=0.6)

# u em cada face vertical (inclui as paredes laterais, onde u = 0)
X_u, Y_u = np.meshgrid(x_u, y_values, indexing="ij")
ax.quiver(X_u, Y_u, u_values/U, np.zeros_like(u_values),
          color="tab:blue", angles="xy", scale_units="xy", scale=escala, width=0.003)

# v em cada face horizontal (inclui fundo e tampa, onde v = 0)
X_v, Y_v = np.meshgrid(x_values, y_v, indexing="ij")
ax.quiver(X_v, Y_v, np.zeros_like(v_values), v_values/U,
          color="tab:red", angles="xy", scale_units="xy", scale=escala, width=0.003)

# CC da tampa: u = U imposta na face superior de cada volume da última linha
ax.quiver(x_values, np.full(N_x, L_y), np.full(N_x, u_CC_top/U), np.zeros(N_x),
          color="tab:green", angles="xy", scale_units="xy", scale=escala, width=0.004)

ax.set_xlim(-0.05, L_x + 0.1)
ax.set_ylim(-0.05, L_y + 0.08)
ax.set_aspect("equal")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title(f"u: azul, v: vermelho, tampa U: verde - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
plt.savefig(f"resultados/{esquema}/grid_velocidades_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")


## ================== TABELAS DAS VELOCIDADES DO GRID (u/U e v/U) ==================
## Tabela de u/U: linhas = y (de cima para baixo), colunas = x das faces verticais
## A primeira linha é a tampa (y = 1), com u = U imposta (CC)
print("\nTabela de u/U  (linhas: y | colunas: x das faces verticais)")
print("   y \\ x " + "".join(f"{x:8.3f}" for x in x_u))
print("1.000 (T)" + "".join(f"{u_CC_top/U:8.3f}" for x in x_u))
for j in range(N_y - 1, -1, -1):
    print(f"{y_values[j]:8.3f} " + "".join(f"{u_values[i,j]/U:8.3f}" for i in range(N_x + 1)))

## Tabela de v/U: linhas = y das faces horizontais (de cima para baixo), colunas = x dos centros
print("\nTabela de v/U  (linhas: y das faces horizontais | colunas: x dos centros)")
print("   y \\ x " + "".join(f"{x:8.3f}" for x in x_values))
for j in range(N_y, -1, -1):
    print(f"{y_v[j]:8.3f} " + "".join(f"{v_values[i,j]/U:8.3f}" for i in range(N_x)))

## Salva as duas tabelas em texto separado por tabulação (cola direto no Word / Planilhas)
with open(f"resultados/{esquema}/tabela_u_{esquema}_N{N_x}_Re{Re}.txt", "w") as f:
    f.write("y \\ x\t" + "\t".join(f"{x:.3f}" for x in x_u) + "\n")
    f.write("1.000 (tampa)\t" + "\t".join(f"{u_CC_top/U:.3f}" for x in x_u) + "\n")
    for j in range(N_y - 1, -1, -1):
        f.write(f"{y_values[j]:.3f}\t" + "\t".join(f"{u_values[i,j]/U:.3f}" for i in range(N_x + 1)) + "\n")
with open(f"resultados/{esquema}/tabela_v_{esquema}_N{N_x}_Re{Re}.txt", "w") as f:
    f.write("y \\ x\t" + "\t".join(f"{x:.3f}" for x in x_values) + "\n")
    for j in range(N_y, -1, -1):
        f.write(f"{y_v[j]:.3f}\t" + "\t".join(f"{v_values[i,j]/U:.3f}" for i in range(N_x)) + "\n")


## ================== TABELAS COM PANDAS (salvar e plotar) ==================


## Tabela de u/U: linhas = y (tampa no topo), colunas = x das faces verticais
linhas_u = [u_CC_top/U * np.ones(N_x + 1)]                  ## tampa (CC)
for j in range(N_y - 1, -1, -1):
    linhas_u.append(u_values[:, j]/U)
df_u = pd.DataFrame(linhas_u,
                    index=["1.000 (T)"] + [f"{y:.3f}" for y in y_values[::-1]],
                    columns=[f"{x:.3f}" for x in x_u])
df_u.index.name = "y \\ x"

## Tabela de v/U: linhas = y das faces horizontais (tampa no topo), colunas = x dos centros
df_v = pd.DataFrame(v_values[:, ::-1].T / U,
                    index=[f"{y:.3f}" for y in y_v[::-1]],
                    columns=[f"{x:.3f}" for x in x_values])
df_v.index.name = "y \\ x"

## Salvar: CSV no padrão brasileiro (abre direto no Excel) e Excel com as duas abas
df_u.round(3).to_csv(f"resultados/{esquema}/tabela_u_{esquema}_N{N_x}_Re{Re}.csv", sep=";", decimal=",")
df_v.round(3).to_csv(f"resultados/{esquema}/tabela_v_{esquema}_N{N_x}_Re{Re}.csv", sep=";", decimal=",")
with pd.ExcelWriter(f"resultados/tabelas_{esquema}_N{N_x}_Re{Re}.xlsx") as planilha:
    df_u.round(3).to_excel(planilha, sheet_name="u_U")
    df_v.round(3).to_excel(planilha, sheet_name="v_U")

## Plot das tabelas: mapa de cores com o valor escrito em cada célula
fig, eixos = plt.subplots(1, 2, figsize=(16, 7))
for ax, df, titulo in zip(eixos, [df_u, df_v], ["u/U", "v/U"]):
    lim = np.max(np.abs(df.values))
    im = ax.imshow(df.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns, rotation=90)
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels(df.index)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"{titulo} - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
    if N_x <= 20:                                   ## números só cabem em malhas pequenas
        for a in range(df.shape[0]):
            for b in range(df.shape[1]):
                cor = "white" if abs(df.values[a, b]) > 0.6*lim else "black"   ## contraste nas células escuras
                ax.text(b, a, f"{df.values[a, b]:.2f}", ha="center", va="center", fontsize=7, color=cor)
    fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(f"resultados/{esquema}/tabelas_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")

plt.show()

