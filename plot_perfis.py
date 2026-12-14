import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


## ================== CASOS A PLOTAR ==================
lista_esquemas = ["uds", "expo"]
lista_malhas   = [10, 50, 100]
lista_Re       = [100, 1000]

cores    = {"uds": "tab:blue", "expo": "tab:red"}
estilos  = {10: ":", 50: "--", 100: "-"}          ## usado no gráfico de convergência de malha
nomes    = {"uds": "UDS", "expo": "Exponencial"}

os.makedirs("resultados/perfis", exist_ok=True)


## ================== REFERÊNCIA: GHIA et al. (1982) ==================
## Tabela I: u/U ao longo da linha vertical em x = 0.5
y_ghia = np.array([1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                   0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000])
u_ghia = {100:  np.array([1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
                          -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000]),
          1000: np.array([1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080,
                          -0.10648, -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000])}

## Tabela II: v/U ao longo da linha horizontal em y = 0.5
x_ghia = np.array([1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                   0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000])
v_ghia = {100:  np.array([0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
                          0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.00000]),
          1000: np.array([0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966, 0.02526,
                          0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.00000])}


## ================== LEITURA DOS PERFIS ==================
## perfis[(esquema, N, Re)] = (y, u/U em x = 0.5, x, v/U em y = 0.5), já com os valores das paredes (CC)
perfis = {}
for esquema in lista_esquemas:
    for N in lista_malhas:
        for Re in lista_Re:
            arquivo = f"resultados/resultado_{esquema}_N{N}_Re{Re}.npz"
            if not os.path.exists(arquivo):
                print(f"*** {arquivo} não encontrado, pulando ***")
                continue
            dados = np.load(arquivo)
            u_values = dados["u"]
            v_values = dados["v"]
            U   = float(dados["U"])
            N_x = int(dados["N_x"])
            N_y = int(dados["N_y"])
            L_x = float(dados["L_x"])
            L_y = float(dados["L_y"])
            dx = L_x/N_x
            dy = L_y/N_y

            ## u em x = 0.5: com N_x par, a face vertical i = N_x/2 está exatamente em x = 0.5
            ## (u fica nos centros em y); CC: u = 0 no fundo e u = U na tampa
            y_perfil = np.concatenate(([0.0], np.linspace(dy/2, L_y - dy/2, N_y), [L_y]))
            u_perfil = np.concatenate(([0.0], u_values[N_x//2, :]/U, [float(dados["u_CC_top"])/U]))

            ## v em y = 0.5: com N_y par, a face horizontal j = N_y/2 está exatamente em y = 0.5
            ## (v fica nos centros em x); CC: v = 0 nas paredes esquerda e direita
            x_perfil = np.concatenate(([0.0], np.linspace(dx/2, L_x - dx/2, N_x), [L_x]))
            v_perfil = np.concatenate(([0.0], v_values[:, N_y//2]/U, [0.0]))

            perfis[(esquema, N, Re)] = (y_perfil, u_perfil, x_perfil, v_perfil)


## ================== GRÁFICOS POR Re E MALHA (UDS x Exponencial x Ghia) ==================
for Re in lista_Re:
    for N in lista_malhas:
        casos = [e for e in lista_esquemas if (e, N, Re) in perfis]
        if len(casos) == 0:
            continue

        fig, (ax_u, ax_v) = plt.subplots(1, 2, figsize=(13, 5.5))
        for esquema in casos:
            y_p, u_p, x_p, v_p = perfis[(esquema, N, Re)]
            ax_u.plot(u_p, y_p, color=cores[esquema], label=nomes[esquema])
            ax_v.plot(x_p, v_p, color=cores[esquema], label=nomes[esquema])
        ax_u.plot(u_ghia[Re], y_ghia, "ko", mfc="none", label="Ghia et al. (1982)")
        ax_v.plot(x_ghia, v_ghia[Re], "ko", mfc="none", label="Ghia et al. (1982)")

        ## eixos fixos (iguais para todas as malhas)
        ax_u.set_xlim(-0.5, 1.05); ax_u.set_ylim(0, 1)
        ax_v.set_xlim(0, 1);       ax_v.set_ylim(-0.6, 0.45)
        ax_u.set_xlabel("u/U"); ax_u.set_ylabel("y")
        ax_v.set_xlabel("x");   ax_v.set_ylabel("v/U")
        ax_u.set_title("u/U na linha vertical x = 0.5")
        ax_v.set_title("v/U na linha horizontal y = 0.5")
        ax_u.axvline(0, color="0.6", lw=0.6)
        ax_v.axhline(0, color="0.6", lw=0.6)
        for ax in (ax_u, ax_v):
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle(f"Re = {Re}, malha {N}x{N}")
        plt.tight_layout()
        plt.savefig(f"resultados/perfis/perfis_N{N}_Re{Re}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


## ================== GRÁFICOS DE CONVERGÊNCIA DE MALHA (um esquema, 3 malhas x Ghia) ==================
for Re in lista_Re:
    for esquema in lista_esquemas:
        malhas = [N for N in lista_malhas if (esquema, N, Re) in perfis]
        if len(malhas) == 0:
            continue

        fig, (ax_u, ax_v) = plt.subplots(1, 2, figsize=(13, 5.5))
        for N in malhas:
            y_p, u_p, x_p, v_p = perfis[(esquema, N, Re)]
            ax_u.plot(u_p, y_p, color=cores[esquema], ls=estilos[N], label=f"{N}x{N}")
            ax_v.plot(x_p, v_p, color=cores[esquema], ls=estilos[N], label=f"{N}x{N}")
        ax_u.plot(u_ghia[Re], y_ghia, "ko", mfc="none", label="Ghia et al. (1982)")
        ax_v.plot(x_ghia, v_ghia[Re], "ko", mfc="none", label="Ghia et al. (1982)")

        ax_u.set_xlim(-0.5, 1.05); ax_u.set_ylim(0, 1)
        ax_v.set_xlim(0, 1);       ax_v.set_ylim(-0.6, 0.45)
        ax_u.set_xlabel("u/U"); ax_u.set_ylabel("y")
        ax_v.set_xlabel("x");   ax_v.set_ylabel("v/U")
        ax_u.set_title("u/U na linha vertical x = 0.5")
        ax_v.set_title("v/U na linha horizontal y = 0.5")
        for ax in (ax_u, ax_v):
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle(f"Convergência de malha - {nomes[esquema]}, Re = {Re}")
        plt.tight_layout()
        plt.savefig(f"resultados/perfis/convergencia_{esquema}_Re{Re}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


## ================== TABELAS NOS PONTOS EXATOS DO GHIA ==================
## A referência fica com os valores originais do artigo; a solução numérica é que é
## interpolada (linearmente) nas posições do Ghia, pois a malha numérica é mais densa
for Re in lista_Re:
    for N in lista_malhas:
        casos = [e for e in lista_esquemas if (e, N, Re) in perfis]
        if len(casos) == 0:
            continue

        tab_u = {"y": y_ghia, "Ghia": u_ghia[Re]}
        tab_v = {"x": x_ghia, "Ghia": v_ghia[Re]}
        for esquema in casos:
            y_p, u_p, x_p, v_p = perfis[(esquema, N, Re)]
            u_int = np.interp(y_ghia, y_p, u_p)
            v_int = np.interp(x_ghia, x_p, v_p)
            tab_u[nomes[esquema]] = u_int
            tab_v[nomes[esquema]] = v_int
            tab_u[f"|{nomes[esquema]} - Ghia|"] = np.abs(u_int - u_ghia[Re])
            tab_v[f"|{nomes[esquema]} - Ghia|"] = np.abs(v_int - v_ghia[Re])

        df_u = pd.DataFrame(tab_u).round(4)
        df_v = pd.DataFrame(tab_v).round(4)

        print(f"\n===== u/U em x = 0.5 | Re = {Re}, malha {N}x{N} =====")
        print(df_u.to_string(index=False))
        print(f"\n===== v/U em y = 0.5 | Re = {Re}, malha {N}x{N} =====")
        print(df_v.to_string(index=False))

        df_u.to_csv(f"resultados/perfis/tabela_u_ghia_N{N}_Re{Re}.csv", sep=";", decimal=",", index=False)
        df_v.to_csv(f"resultados/perfis/tabela_v_ghia_N{N}_Re{Re}.csv", sep=";", decimal=",", index=False)


## ================== RESUMO DOS PICOS (todos os casos) ==================
## u mínimo em x = 0.5, v máximo e v mínimo em y = 0.5, com o erro em relação ao Ghia
linhas = []
for Re in lista_Re:
    u_min_g = np.min(u_ghia[Re]); v_max_g = np.max(v_ghia[Re]); v_min_g = np.min(v_ghia[Re])
    linhas.append([Re, "Ghia (129x129)", u_min_g, v_max_g, v_min_g, 0.0, 0.0, 0.0])
    for esquema in lista_esquemas:
        for N in lista_malhas:
            if (esquema, N, Re) not in perfis:
                continue
            y_p, u_p, x_p, v_p = perfis[(esquema, N, Re)]
            u_min = np.min(u_p); v_max = np.max(v_p); v_min = np.min(v_p)
            linhas.append([Re, f"{nomes[esquema]} {N}x{N}", u_min, v_max, v_min,
                           100*(u_min - u_min_g)/u_min_g,
                           100*(v_max - v_max_g)/v_max_g,
                           100*(v_min - v_min_g)/v_min_g])

df_picos = pd.DataFrame(linhas, columns=["Re", "Caso", "u/U mín", "v/U máx", "v/U mín",
                                         "erro u mín (%)", "erro v máx (%)", "erro v mín (%)"]).round(4)
print("\n===== Resumo dos picos =====")
print(df_picos.to_string(index=False))
df_picos.to_csv("resultados/perfis/resumo_picos.csv", sep=";", decimal=",", index=False)


