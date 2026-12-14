import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

## ================== CASOS A PLOTAR ==================
## O script roda todos os casos da lista; os que ainda não existem são pulados
lista_esquemas = ["uds", "expo"]
lista_malhas   = [10, 50, 100]
lista_Re       = [100, 1000]


for esquema_caso in lista_esquemas:
    for N_caso in lista_malhas:
        for Re_caso in lista_Re:
            arquivo = f"resultados/resultado_{esquema_caso}_N{N_caso}_Re{Re_caso}.npz"
            if not os.path.exists(arquivo):                  ## caso ainda não rodado
                print(f"\n*** {arquivo} não encontrado, pulando ***")
                continue
            print(f"\n================ {arquivo} ================")
            os.makedirs(f"resultados/{esquema_caso}", exist_ok=True)   ## pasta das figuras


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


            ## ================== ESCALA FIXA (igual para todas as malhas, esquemas e Re) ==================
            ## Pelas CC, T fica entre a menor e a maior temperatura das paredes (1 e 2)
            T_min = min(phi_CC_left, phi_CC_right, phi_CC_bot, phi_CC_top)
            T_max = max(phi_CC_left, phi_CC_right, phi_CC_bot, phi_CC_top)
            niveis_T = np.linspace(T_min, T_max, 11)       ## isotermas sempre nos mesmos valores (1.0, 1.1, ..., 2.0)
            n_ticks = 10                                   ## número máximo de posições escritas em cada eixo da tabela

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
            mapa = ax.pcolormesh(x_f, y_f, T_values.T, cmap="inferno", shading="flat", vmin=T_min, vmax=T_max)
            fig.colorbar(mapa, ax=ax, label="T")

            X_c, Y_c = np.meshgrid(x_values, y_values, indexing="ij")
            isotermas = ax.contour(X_c, Y_c, T_values, levels=niveis_T, colors="white", linewidths=0.7)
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

            df_T.round(3).to_csv(f"resultados/{esquema}/tabela_T_{esquema}_N{N_x}_Re{Re}.csv", sep=";", decimal=",")

            ## Plot da tabela (valores escritos só em malhas pequenas)
            fig2, ax2 = plt.subplots(figsize=(9, 7))
            im = ax2.imshow(df_T.values, cmap="inferno", aspect="auto", vmin=T_min, vmax=T_max)   ## escala fixa
            ## Só alguns rótulos nos eixos, para não sobrepor nas malhas 50 e 100
            passo_x = max(1, N_x // n_ticks)
            passo_y = max(1, N_y // n_ticks)
            ax2.set_xticks(range(0, N_x, passo_x)); ax2.set_xticklabels(df_T.columns[::passo_x], rotation=90)
            ax2.set_yticks(range(0, N_y, passo_y)); ax2.set_yticklabels(df_T.index[::passo_y])
            ax2.set_xlabel("x"); ax2.set_ylabel("y")
            ax2.set_title(f"Tabela de T - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
            if N_x <= 20:
                T_meio = 0.5 * (T_min + T_max)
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
            mapa3 = ax3.pcolormesh(x_f, y_f, T_values.T, cmap="inferno", shading="flat", vmin=T_min, vmax=T_max)
            fig3.colorbar(mapa3, ax=ax3, label="T")
            isotermas3 = ax3.contour(X_c, Y_c, T_values, levels=niveis_T, colors="white", linewidths=0.7)
            ax3.clabel(isotermas3, fontsize=7, fmt="%.2f")
            ax3.quiver(X_c[::passo, ::passo], Y_c[::passo, ::passo],
                       q_cond_x[::passo, ::passo]/q_max, q_cond_y[::passo, ::passo]/q_max,
                       color="lime", width=0.003)
            ax3.set_aspect("equal")
            ax3.set_xlim(0, L_x); ax3.set_ylim(0, L_y)
            ax3.set_xlabel("x"); ax3.set_ylabel("y")
            ax3.set_title(f"Condução de calor (-Gamma grad T) - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
            plt.savefig(f"resultados/{esquema}/conducao_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")

            plt.close("all")   ## fecha as figuras deste caso (evita abrir dezenas de janelas)


