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


            ## ================== ESCALAS FIXAS (iguais para todas as malhas, esquemas e Re) ==================
            lim_u   = 1.0       ## u/U vai de -1 a 1 (a tampa tem u/U = 1)
            lim_v   = 0.6       ## |v/U| máximo esperado (Ghia: v/U mínimo ~ -0.52 em Re = 1000)
            psi_min = -0.12     ## psi/(U h) mínimo esperado (Ghia: ~ -0.118 em Re = 1000)
            n_ticks = 10        ## número máximo de posições escritas em cada eixo das tabelas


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
            for ax, df, titulo, lim in zip(eixos, [df_u, df_v], ["u/U", "v/U"], [lim_u, lim_v]):
                im = ax.imshow(df.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")   ## escala fixa
                ## Só alguns rótulos nos eixos, para não sobrepor nas malhas 50 e 100
                passo_x = max(1, df.shape[1] // n_ticks)
                passo_y = max(1, df.shape[0] // n_ticks)
                ax.set_xticks(range(0, df.shape[1], passo_x)); ax.set_xticklabels(df.columns[::passo_x], rotation=90)
                ax.set_yticks(range(0, df.shape[0], passo_y)); ax.set_yticklabels(df.index[::passo_y])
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


            ## ================== LINHAS DE CORRENTE (função de corrente psi) ==================
            ## psi fica nos vértices dos volumes: x dos vértices = x_u, y dos vértices = y_v
            ## u = dpsi/dy -> psi(i,j) = psi(i,j-1) + u * dy, subindo cada coluna de vértices
            ## CC: psi = 0 no fundo (início da integração); as paredes são impermeáveis
            h = L_y                                         ## comprimento de referência (lado da cavidade)
            psi = np.zeros((N_x + 1, N_y + 1))
            for i in range(N_x + 1):
                for j in range(1, N_y + 1):
                    psi[i,j] = psi[i,j-1] + u_values[i,j-1] * dy
            psi_adm = psi / (U * h)                         ## adimensional, como no Ghia


            ## Conferência por v = -dpsi/dx: integrando v da esquerda para a direita deve dar o mesmo psi
            ## CC: psi = 0 na parede esquerda
            psi_v = np.zeros((N_x + 1, N_y + 1))
            for j in range(N_y + 1):
                for i in range(1, N_x + 1):
                    psi_v[i,j] = psi_v[i-1,j] - v_values[i-1,j] * dx

            i_min, j_min = np.unravel_index(np.argmin(psi_adm), psi_adm.shape)

            print(f"\nFunção de corrente - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
            print("psi/(U h) na tampa (deve ser ~0):          ", np.max(np.abs(psi_adm[:, N_y])))
            print("psi/(U h) na parede direita (deve ser ~0): ", np.max(np.abs(psi_adm[N_x, :])))
            print("Diferença máx. entre integrar u e v:       ", np.max(np.abs(psi - psi_v)) / (U * h))
            print(f"psi mínimo (centro do vórtice principal) = {psi_adm[i_min, j_min]:.5f}"
                  f"  em x = {x_u[i_min]:.3f}, y = {y_v[j_min]:.3f}")
            print(f"psi máximo (vórtices secundários)        = {np.max(psi_adm):.2e}")


            ## Níveis da Tabela III do Ghia et al. (1982) - conferir no artigo
            ## negativos (letras a..m): vórtice principal | positivos (números 0..10): vórtices secundários
            niveis_principal  = [-0.1175, -0.115, -0.11, -0.1, -0.09, -0.07, -0.05, -0.03, -0.01,
                                 -1.0e-4, -1.0e-5, -1.0e-7, -1.0e-10]
            niveis_secundario = [1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 5.0e-5, 1.0e-4, 2.5e-4,
                                 5.0e-4, 1.0e-3, 1.5e-3, 3.0e-3]

            ## Setas da velocidade (média nos centros) para mostrar o sentido da rotação
            u_centro = 0.5 * (u_values[:-1, :] + u_values[1:, :])   ## u interpolado nos centros
            v_centro = 0.5 * (v_values[:, :-1] + v_values[:, 1:])   ## v interpolado nos centros

            fig, ax = plt.subplots(figsize=(8, 7))
            X_vt, Y_vt = np.meshgrid(x_u, y_v, indexing="ij")      ## vértices
            mapa = ax.pcolormesh(X_vt, Y_vt, psi_adm, cmap="viridis", shading="gouraud", vmin=psi_min, vmax=0.0)   ## escala fixa
            fig.colorbar(mapa, ax=ax, label=r"/(Uh)")

            ax.contour(X_vt, Y_vt, psi_adm, levels=niveis_principal,
                       colors="white", linewidths=0.8, linestyles="solid")
            if np.max(psi_adm) > niveis_secundario[0]:     ## só desenha se existir vórtice secundário
                ax.contour(X_vt, Y_vt, psi_adm, levels=niveis_secundario,
                           colors="red", linewidths=0.8, linestyles="solid")

            ax.plot(x_u[i_min], y_v[j_min], "w+", markersize=10)   ## centro do vórtice principal

            X_c, Y_c = np.meshgrid(x_values, y_values, indexing="ij")
            passo = max(1, N_x // 10)                       ## no máximo ~10 x 10 setas
            ax.quiver(X_c[::passo, ::passo], Y_c[::passo, ::passo],
                      u_centro[::passo, ::passo]/U, v_centro[::passo, ::passo]/U,
                      color="cyan", width=0.003)

            ax.set_aspect("equal")
            ax.set_xlim(0, L_x); ax.set_ylim(0, L_y)
            ax.set_xlabel("x"); ax.set_ylabel("y")
            ax.set_title(f"Linhas de corrente - {esquema}, Re = {Re}, malha {N_x}x{N_y}")
            plt.savefig(f"resultados/{esquema}/streamlines_{esquema}_N{N_x}_Re{Re}.png", dpi=150, bbox_inches="tight")


            plt.close("all")   ## fecha as figuras deste caso (evita abrir dezenas de janelas)


