import numpy as np

## Dados do problema
gama = 1.0
mu = 1.0
N_x = 100 ## Tamanho da malha em x
N_y = 100 ## Tamanho da malha em y
L_x = 1.0 ## Comprimento do domínio em x
L_y = 1.0 ## Comprimento do domínio em y
h = 1.0
rho = 1.0
Re = 100  ## 100 ou 1000

U = Re * mu / (rho * h)

dx = L_x/N_x
dy = L_y/N_y

## Inputs pessoais para o problema
dt = 0.1
t = 0.0
n = 0

## Condiçoes de contorno
phi_CC_left = 1.0
phi_CC_bot = 1.0
phi_CC_top = 2.0
phi_CC_right = 1.0

u_CC_left = 0.0
u_CC_bot = 0.0
u_CC_top = U
u_CC_right = 0.0

v_CC_left = 0.0
v_CC_bot = 0.0
v_CC_top = 0.0
v_CC_right = 0.0

#Limite para verificar se atingiu o equilíbrio
TOL = 1.0e-6 ## Tolerancia para os resíduos de balanço do movimento e da energia
max_iter = 20 ## Máximo de iterações no PRIME para corrigir calcular o balanço de movimento com as velocidades corrigidas antes de avançar no tempo
TOL_t = 1.0e-6 ## Tolerância para sair do loop do transiente
N_steps = 10000 ## Máximo de timesteps, se atingir é porque não chegou no RP
n_varreduras = 2 ##Varreduras no TDMA da pressão dentro de uma mesma iteração

## Criação de vetores
x_values = np.linspace(dx/2, L_x - dx/2, N_x) ## Vetor posição X dos centros dos V.C.
y_values = np.linspace(dy/2, L_y - dy/2, N_y) ## Vetor posição Y dos centros dos V.C.

## Vetores de Velocidade e Pressão
u_values = np.zeros((N_x+1, N_y))
v_values = np.zeros((N_x, N_y+1))

## Estabelecendo as condições de contorno nas faces
u_values[0,:]   = u_CC_left
u_values[N_x,:] = u_CC_right
v_values[:,0]   = v_CC_bot
v_values[:,N_y] = v_CC_top

u_values_old = u_values.copy()
v_values_old = v_values.copy()
u_values_iter = u_values.copy()
v_values_iter = v_values.copy()
p_values = np.zeros((N_x, N_y))

## Vetores para Temperatura
phi_values = np.zeros((N_x, N_y)) ## Vetor da variável da iteração atual para cada V.C. (inicialmente zero)
phi_values_old = phi_values.copy() ## Vetor de variável do t anterior para cada V.C.(inicialmente zero)
phi_values_iter = phi_values.copy() ## Vetor de variável da iteração anterior para cada V.C.(inicalmente zero)

## Vetores dos coeficientes em u, v, P e T
AP_u = np.zeros((N_x + 1,N_y))
AW_u = np.zeros((N_x + 1,N_y))
AE_u = np.zeros((N_x + 1,N_y))
AN_u = np.zeros((N_x + 1,N_y))
AS_u = np.zeros((N_x + 1,N_y))
BP_u = np.zeros((N_x + 1,N_y))
d_u = np.zeros((N_x + 1,N_y))
u_hat = np.zeros((N_x + 1,N_y))

AP_v = np.zeros((N_x,N_y + 1))
AW_v = np.zeros((N_x,N_y + 1))
AE_v = np.zeros((N_x,N_y + 1))
AN_v = np.zeros((N_x,N_y + 1))
AS_v = np.zeros((N_x,N_y + 1))
BP_v = np.zeros((N_x,N_y + 1))
d_v = np.zeros((N_x,N_y + 1))
v_hat = np.zeros((N_x,N_y + 1))

AP_p = np.zeros((N_x,N_y))
AW_p = np.zeros((N_x,N_y))
AE_p = np.zeros((N_x,N_y))
AN_p = np.zeros((N_x,N_y))
AS_p = np.zeros((N_x,N_y))
BP_p = np.zeros((N_x,N_y))

AP_arr = np.zeros((N_x,N_y))
AW_arr = np.zeros((N_x,N_y))
AE_arr = np.zeros((N_x,N_y))
AN_arr = np.zeros((N_x,N_y))
AS_arr = np.zeros((N_x,N_y))
BP_arr = np.zeros((N_x,N_y))

## Definições da dinâmica do problema
transiente = True ## Define se será avaliado o problema com transiente (True) ou no regime permanente (False)
metodo = "tdma"
esquema = "expo"

M_P = rho * dx * dy
M_P_0 = rho * dx * dy #Considerando rho constante

if transiente == True:
    A_P_0 = M_P_0/dt
    A_P_T = M_P/dt
else:
    A_P_0 = 0.0
    A_P_T = 0.0


variacao = 999999.0
while (variacao > TOL_t) and (n < N_steps): ## Avançar no tempo até regime permanente
    k_iter = 0
    RES_PRIME = 999999.0

    while RES_PRIME > TOL and k_iter < max_iter: ## Corrigir u e v com PRIME até convergir
        u_values_iter = u_values.copy()
        v_values_iter = v_values.copy()

        ## Calculando coeficientes de u
        for j in range (N_y):
            for i in range  (1 , N_x):

                u_e = 0.5 * (u_values_iter[i,j] + u_values_iter[i+1,j])
                u_w = 0.5 * (u_values_iter[i,j] + u_values_iter[i-1,j])
                v_n = 0.5 * (v_values_iter[i,j+1] + v_values_iter[i-1,j+1])
                v_s = 0.5 * (v_values_iter[i,j] + v_values_iter[i-1,j])

                Pe_e = rho * u_e * dx/mu
                Pe_w = rho * u_w * dx/mu
                Pe_n = rho * v_n * dy/mu
                Pe_s = rho * v_s * dy/mu

                if esquema =="wuds":
                    alfa_e = Pe_e**2/(10 + 2*(Pe_e**2)) * np.sign(Pe_e)
                    alfa_w = Pe_w**2/(10 + 2*(Pe_w**2)) * np.sign(Pe_w)
                    alfa_n = Pe_n**2/(10 + 2*(Pe_n**2)) * np.sign(Pe_n)
                    alfa_s = Pe_s**2/(10 + 2*(Pe_s**2)) * np.sign(Pe_s)

                    beta_e = (1 + 0.005 * (Pe_e**2))/(1 + 0.05 * (Pe_e**2))
                    beta_w = (1 + 0.005 * (Pe_w**2))/(1 + 0.05 * (Pe_w**2))
                    beta_n = (1 + 0.005 * (Pe_n**2))/(1 + 0.05 * (Pe_n**2))
                    beta_s = (1 + 0.005 * (Pe_s**2))/(1 + 0.05 * (Pe_s**2))

                if esquema =="uds":
                    alfa_e = 0.5 * np.sign(Pe_e)
                    alfa_w = 0.5 * np.sign(Pe_w)
                    alfa_n = 0.5 * np.sign(Pe_n)
                    alfa_s = 0.5 * np.sign(Pe_s)

                    beta_e = 1.0
                    beta_w = 1.0
                    beta_n = 1.0
                    beta_s = 1.0

                if esquema == "expo":
                    ## alfa: forma equivalente sem 0/0
                    alfa_e = 0.5 - 1.0/(1.0 + np.exp(Pe_e/2))
                    alfa_w = 0.5 - 1.0/(1.0 + np.exp(Pe_w/2))
                    alfa_n = 0.5 - 1.0/(1.0 + np.exp(Pe_n/2))
                    alfa_s = 0.5 - 1.0/(1.0 + np.exp(Pe_s/2))

                    ## Para evitar 0/0, precisamos avaliar o valor de Pe
                    if abs(Pe_e) > 1.0e-8:
                        beta_e = Pe_e * np.exp(Pe_e/2) / (np.exp(Pe_e) - 1)
                    else:
                        beta_e = 1.0
                    if abs(Pe_w) > 1.0e-8:
                        beta_w = Pe_w * np.exp(Pe_w/2) / (np.exp(Pe_w) - 1)
                    else:
                        beta_w = 1.0
                    if abs(Pe_n) > 1.0e-8:
                        beta_n = Pe_n * np.exp(Pe_n/2) / (np.exp(Pe_n) - 1)
                    else:
                        beta_n = 1.0
                    if abs(Pe_s) > 1.0e-8:
                        beta_s = Pe_s * np.exp(Pe_s/2) / (np.exp(Pe_s) - 1)
                    else:
                        beta_s = 1.0

                AE_u[i,j] = - rho * dy * u_e * (0.5 - alfa_e) + (beta_e * mu * dy/dx)
                AW_u[i,j] = + rho * dy * u_w * (0.5 + alfa_w) + (beta_w * mu * dy/dx)
                AN_u[i,j] = - rho * dx * v_n * (0.5 - alfa_n) + (beta_n * mu * dx/dy)
                AS_u[i,j] = + rho * dx * v_s * (0.5 + alfa_s) + (beta_s * mu * dx/dy)

                BP_u[i,j] = A_P_0 * u_values_old[i,j]
                AP_u[i,j] = AW_u[i,j] + AE_u[i,j] + AN_u[i,j] + AS_u[i,j] + A_P_T

                if j == N_y - 1: ## Se estiver na face do topo, AN_u é zero e BP tem o termo com u_CC_top
                    AN_u[i,j] = 0.0
                    AP_u[i,j] = AW_u[i,j] + AE_u[i,j] + AS_u[i,j] + A_P_T + 2 * mu * dx/dy
                    BP_u[i,j] = BP_u[i,j] + (2 * mu * dx/dy * u_CC_top)

                if j == 0: ## Se estiver na face inferior, AS_u é zero e BP tem o termo com u_CC_bot
                    AS_u[i,j] = 0.0
                    AP_u[i,j] = AW_u[i,j] + AE_u[i,j] + AN_u[i,j] + A_P_T + 2 * mu * dx/dy
                    BP_u[i,j] = BP_u[i,j] + (2 * mu * dx/dy * u_CC_bot)
                d_u[i,j] = dy/AP_u[i,j]

        ## Calculando coeficientes de v
        for j in range (1 , N_y):
            for i in range  (N_x):

                u_e = 0.5 * (u_values_iter[i+1,j] + u_values_iter[i+1,j-1])
                u_w = 0.5 * (u_values_iter[i,j] + u_values_iter[i,j-1])
                v_n = 0.5 * (v_values_iter[i,j] + v_values_iter[i,j+1])
                v_s = 0.5 * (v_values_iter[i,j-1] + v_values_iter[i,j])

                Pe_e = rho * u_e * dx/mu
                Pe_w = rho * u_w * dx/mu
                Pe_n = rho * v_n * dy/mu
                Pe_s = rho * v_s * dy/mu

                if esquema =="wuds":
                    alfa_e = Pe_e**2/(10 + 2*(Pe_e**2)) * np.sign(Pe_e)
                    alfa_w = Pe_w**2/(10 + 2*(Pe_w**2)) * np.sign(Pe_w)
                    alfa_n = Pe_n**2/(10 + 2*(Pe_n**2)) * np.sign(Pe_n)
                    alfa_s = Pe_s**2/(10 + 2*(Pe_s**2)) * np.sign(Pe_s)

                    beta_e = (1 + 0.005 * (Pe_e**2))/(1 + 0.05 * (Pe_e**2))
                    beta_w = (1 + 0.005 * (Pe_w**2))/(1 + 0.05 * (Pe_w**2))
                    beta_n = (1 + 0.005 * (Pe_n**2))/(1 + 0.05 * (Pe_n**2))
                    beta_s = (1 + 0.005 * (Pe_s**2))/(1 + 0.05 * (Pe_s**2))

                if esquema =="uds":
                    alfa_e = 0.5 * np.sign(Pe_e)
                    alfa_w = 0.5 * np.sign(Pe_w)
                    alfa_n = 0.5 * np.sign(Pe_n)
                    alfa_s = 0.5 * np.sign(Pe_s)

                    beta_e = 1.0
                    beta_w = 1.0
                    beta_n = 1.0
                    beta_s = 1.0

                if esquema == "expo":
                    ## alfa: forma equivalente sem 0/0
                    alfa_e = 0.5 - 1.0/(1.0 + np.exp(Pe_e/2))
                    alfa_w = 0.5 - 1.0/(1.0 + np.exp(Pe_w/2))
                    alfa_n = 0.5 - 1.0/(1.0 + np.exp(Pe_n/2))
                    alfa_s = 0.5 - 1.0/(1.0 + np.exp(Pe_s/2))

                    ## Para evitar 0/0, precisamos avaliar o valor de Pe
                    if abs(Pe_e) > 1.0e-8:
                        beta_e = Pe_e * np.exp(Pe_e/2) / (np.exp(Pe_e) - 1)
                    else:
                        beta_e = 1.0
                    if abs(Pe_w) > 1.0e-8:
                        beta_w = Pe_w * np.exp(Pe_w/2) / (np.exp(Pe_w) - 1)
                    else:
                        beta_w = 1.0
                    if abs(Pe_n) > 1.0e-8:
                        beta_n = Pe_n * np.exp(Pe_n/2) / (np.exp(Pe_n) - 1)
                    else:
                        beta_n = 1.0
                    if abs(Pe_s) > 1.0e-8:
                        beta_s = Pe_s * np.exp(Pe_s/2) / (np.exp(Pe_s) - 1)
                    else:
                        beta_s = 1.0

                AE_v[i,j] = - rho * dy * u_e * (0.5 - alfa_e) + (beta_e * mu * dy/dx)
                AW_v[i,j] = + rho * dy * u_w * (0.5 + alfa_w) + (beta_w * mu * dy/dx)
                AN_v[i,j] = - rho * dx * v_n * (0.5 - alfa_n) + (beta_n * mu * dx/dy)
                AS_v[i,j] = + rho * dx * v_s * (0.5 + alfa_s) + (beta_s * mu * dx/dy)

                BP_v[i,j] = A_P_0 * v_values_old[i,j]
                AP_v[i,j] = AW_v[i,j] + AE_v[i,j] + AN_v[i,j] + AS_v[i,j] + A_P_T

                if i == 0: ## Se estiver na face da esquerda, AW_v é zero e BP tem o termo com v_CC_left
                    AW_v[i,j] = 0.0
                    AP_v[i,j] = AE_v[i,j] + AN_v[i,j] + AS_v[i,j] + A_P_T + 2 * mu * dy/dx
                    BP_v[i,j] = BP_v[i,j] + (2 * mu * dy/dx * v_CC_left)

                if i == N_x - 1: ## Se estiver na face da direita, AE_v é zero e BP tem o termo com v_CC_right
                    AE_v[i,j] = 0.0
                    AP_v[i,j] = AW_v[i,j] + AN_v[i,j] + AS_v[i,j] + A_P_T + 2 * mu * dy/dx
                    BP_v[i,j] = BP_v[i,j] + (2 * mu * dy/dx * v_CC_right)
                d_v[i,j] = dx/AP_v[i,j]

        ## u_hat
        for j in range(N_y):
            for i in range(1, N_x):
                if j == N_y - 1:      # tampa: AN_u = 0 
                    u_hat[i,j] = (AE_u[i,j]*u_values_iter[i+1,j] + AW_u[i,j]*u_values_iter[i-1,j]
                                + AN_u[i,j]*u_CC_top + AS_u[i,j]*u_values_iter[i,j-1]
                                + BP_u[i,j]) / AP_u[i,j]
                elif j == 0:          # fundo: AS_u = 0
                    u_hat[i,j] = (AE_u[i,j]*u_values_iter[i+1,j] + AW_u[i,j]*u_values_iter[i-1,j]
                                + AN_u[i,j]*u_values_iter[i,j+1] + AS_u[i,j]*u_CC_bot
                                + BP_u[i,j]) / AP_u[i,j]
                else:                 # interior
                    u_hat[i,j] = (AE_u[i,j]*u_values_iter[i+1,j] + AW_u[i,j]*u_values_iter[i-1,j]
                                + AN_u[i,j]*u_values_iter[i,j+1] + AS_u[i,j]*u_values_iter[i,j-1]
                                + BP_u[i,j]) / AP_u[i,j]

        ## v_hat
        for j in range(1, N_y):
            for i in range(N_x):
                if i == N_x - 1:      # parede direita: AE_v = 0
                    v_hat[i,j] = (AE_v[i,j]*v_CC_right + AW_v[i,j]*v_values_iter[i-1,j]
                                + AN_v[i,j]*v_values_iter[i,j+1] + AS_v[i,j]*v_values_iter[i,j-1]
                                + BP_v[i,j]) / AP_v[i,j]
                elif i == 0:          # parede esquerda: AW_v = 0
                    v_hat[i,j] = (AE_v[i,j]*v_values_iter[i+1,j] + AW_v[i,j]*v_CC_left
                                + AN_v[i,j]*v_values_iter[i,j+1] + AS_v[i,j]*v_values_iter[i,j-1]
                                + BP_v[i,j]) / AP_v[i,j]
                else:                 # interior
                    v_hat[i,j] = (AE_v[i,j]*v_values_iter[i+1,j] + AW_v[i,j]*v_values_iter[i-1,j]
                                + AN_v[i,j]*v_values_iter[i,j+1] + AS_v[i,j]*v_values_iter[i,j-1]
                                + BP_v[i,j]) / AP_v[i,j]

        ## Coeficientes da pressão
        for j in range(N_y):
            for i in range(N_x):

                # coeficientes e velocidades "chapéu" nas faces (caso interior)
                AE_p[i,j] = rho * dy * d_u[i+1,j]
                AW_p[i,j] = rho * dy * d_u[i,j]
                AN_p[i,j] = rho * dx * d_v[i,j+1]
                AS_p[i,j] = rho * dx * d_v[i,j]

                u_hat_e = u_hat[i+1,j]
                u_hat_w = u_hat[i,j]
                v_hat_n = v_hat[i,j+1]
                v_hat_s = v_hat[i,j]

                # paredes: velocidade conhecida, não depende da pressão
                if i == 0:                  # parede esquerda
                    AW_p[i,j] = 0.0
                    u_hat_w = u_CC_left
                if i == N_x - 1:            # parede direita
                    AE_p[i,j] = 0.0
                    u_hat_e = u_CC_right
                if j == 0:                  # fundo
                    AS_p[i,j] = 0.0
                    v_hat_s = v_CC_bot
                if j == N_y - 1:            # tampa (v = 0; a tampa só tem u)
                    AN_p[i,j] = 0.0
                    v_hat_n = v_CC_top

                AP_p[i,j] = AE_p[i,j] + AW_p[i,j] + AN_p[i,j] + AS_p[i,j]

                BP_p[i,j] = - ( rho * dy * (u_hat_e - u_hat_w) + rho * dx * (v_hat_n - v_hat_s) )

        ## TDMA
        for k_p in range(n_varreduras):

            ## ---------- Varredura em x (linha a linha) ----------
            for j in range(N_y):
                Am = np.zeros(N_x);
                Bm = np.zeros(N_x);
                Cm = np.zeros(N_x)
                Dm = np.zeros(N_x);
                Pm = np.zeros(N_x);
                Qm = np.zeros(N_x)

                for i in range(N_x):
                    # vizinhos norte e sul vão para o termo independente
                    if j == 0:                          # fundo: sem vizinho sul
                        p_N = p_values[i,j+1]
                        p_S = 0.0
                    elif j == N_y - 1:                # tampa: sem vizinho norte
                        p_N = 0.0
                        p_S = p_values[i,j-1]
                    else:
                        p_N = p_values[i,j+1]
                        p_S = p_values[i,j-1]

                    Am[i] = AP_p[i,j]
                    Bm[i] = -AE_p[i,j]
                    Cm[i] = -AW_p[i,j]
                    Dm[i] = AN_p[i,j]*p_N + AS_p[i,j]*p_S + BP_p[i,j]

                    if i == 0:
                        Pm[i] = -Bm[i]/Am[i]
                        Qm[i] =  Dm[i]/Am[i]
                    else:
                        Pm[i] = -Bm[i]/(Am[i] + Cm[i]*Pm[i-1])
                        Qm[i] = (Dm[i] - Cm[i]*Qm[i-1])/(Am[i] + Cm[i]*Pm[i-1])

                # retrossubstituição
                p_values[N_x-1, j] = Qm[N_x-1]
                for i in range(N_x-2, -1, -1):
                    p_values[i,j] = Pm[i]*p_values[i+1,j] + Qm[i]

            ## ---------- Varredura em y (coluna a coluna) ----------
            for i in range(N_x):
                Am = np.zeros(N_y);  Bm = np.zeros(N_y);  Cm = np.zeros(N_y)
                Dm = np.zeros(N_y);  Pm = np.zeros(N_y);  Qm = np.zeros(N_y)

                for j in range(N_y):
                    # vizinhos leste e oeste vão para o termo independente
                    if i == 0:                          # parede esquerda: sem vizinho oeste
                        p_E = p_values[i+1,j];
                        p_W = 0.0
                    elif i == N_x - 1:                  # parede direita: sem vizinho leste
                        p_E = 0.0;
                        p_W = p_values[i-1,j]
                    else:
                        p_E = p_values[i+1,j];
                        p_W = p_values[i-1,j]

                    Am[j] = AP_p[i,j]
                    Bm[j] = -AN_p[i,j]
                    Cm[j] = -AS_p[i,j]
                    Dm[j] = AE_p[i,j]*p_E + AW_p[i,j]*p_W + BP_p[i,j]

                    if j == 0:
                        Pm[j] = -Bm[j]/Am[j]
                        Qm[j] =  Dm[j]/Am[j]
                    else:
                        Pm[j] = -Bm[j]/(Am[j] + Cm[j]*Pm[j-1])
                        Qm[j] = (Dm[j] - Cm[j]*Qm[j-1])/(Am[j] + Cm[j]*Pm[j-1])

                p_values[i, N_y-1] = Qm[N_y-1]
                for j in range(N_y-2, -1, -1):
                    p_values[i,j] = Pm[j]*p_values[i,j+1] + Qm[j]

        ## Fixar o nível da pressão (só diferenças importam)
        p_values = p_values - p_values[0,0]

        ## Correção de u
        for j in range(N_y):
            for i in range(1, N_x):
                u_values[i,j] = u_hat[i,j] - d_u[i,j] * (p_values[i,j] - p_values[i-1,j])

        ## Correção de v
        for j in range(1, N_y):
            for i in range(N_x):
                v_values[i,j] = v_hat[i,j] - d_v[i,j] * (p_values[i,j] - p_values[i,j-1])

        ## Resíduo por balanço: equação de u
        RES_u = np.zeros((N_x + 1, N_y))
        for j in range(N_y):
            for i in range(1, N_x):
                if j == N_y - 1:      # tampa: AN_u = 0
                    R = (AE_u[i,j]*u_values[i+1,j] + AW_u[i,j]*u_values[i-1,j]
                         + AN_u[i,j]*u_CC_top + AS_u[i,j]*u_values[i,j-1] + BP_u[i,j]
                         - (p_values[i,j] - p_values[i-1,j])*dy - AP_u[i,j]*u_values[i,j])
                elif j == 0:          # fundo: AS_u = 0
                    R = (AE_u[i,j]*u_values[i+1,j] + AW_u[i,j]*u_values[i-1,j]
                         + AN_u[i,j]*u_values[i,j+1] + AS_u[i,j]*u_CC_bot + BP_u[i,j]
                         - (p_values[i,j] - p_values[i-1,j])*dy - AP_u[i,j]*u_values[i,j])
                else:                 # interior
                    R = (AE_u[i,j]*u_values[i+1,j] + AW_u[i,j]*u_values[i-1,j]
                         + AN_u[i,j]*u_values[i,j+1] + AS_u[i,j]*u_values[i,j-1] + BP_u[i,j]
                         - (p_values[i,j] - p_values[i-1,j])*dy - AP_u[i,j]*u_values[i,j])
                RES_u[i,j] = np.abs(R)

        ## Resíduo por balanço: equação de v
        RES_v = np.zeros((N_x, N_y + 1))
        for j in range(1, N_y):
            for i in range(N_x):
                if i == N_x - 1:      # parede direita: AE_v = 0
                    R = (AE_v[i,j]*v_CC_right + AW_v[i,j]*v_values[i-1,j]
                         + AN_v[i,j]*v_values[i,j+1] + AS_v[i,j]*v_values[i,j-1] + BP_v[i,j]
                         - (p_values[i,j] - p_values[i,j-1])*dx - AP_v[i,j]*v_values[i,j])
                elif i == 0:          # parede esquerda: AW_v = 0
                    R = (AE_v[i,j]*v_values[i+1,j] + AW_v[i,j]*v_CC_left
                         + AN_v[i,j]*v_values[i,j+1] + AS_v[i,j]*v_values[i,j-1] + BP_v[i,j]
                         - (p_values[i,j] - p_values[i,j-1])*dx - AP_v[i,j]*v_values[i,j])
                else:                 # interior
                    R = (AE_v[i,j]*v_values[i+1,j] + AW_v[i,j]*v_values[i-1,j]
                         + AN_v[i,j]*v_values[i,j+1] + AS_v[i,j]*v_values[i,j-1] + BP_v[i,j]
                         - (p_values[i,j] - p_values[i,j-1])*dx - AP_v[i,j]*v_values[i,j])
                RES_v[i,j] = np.abs(R)

        ## Resíduo normalizado pelo fluxo de quantidade de movimento de referência
        RES_PRIME = max(np.max(RES_u), np.max(RES_v)) / (rho * U**2 * dy)
        k_iter = k_iter + 1

    variacao = max(np.max(np.abs(u_values - u_values_old)), np.max(np.abs(v_values - v_values_old))) / U
    u_values_old = u_values.copy()
    v_values_old = v_values.copy()
    t = t + dt
    n = n + 1
    print(f"Passo {n}, t = {t:.3f}, iter = {k_iter}, variaçao = {variacao:.2e}")

## ================== VERIFICAÇÃO DO ESCOAMENTO ==================
# 1. Resíduo de massa em cada volume de pressão (deve ser ~0)
res_massa = np.zeros((N_x, N_y))
for j in range(N_y):
    for i in range(N_x):
        res_massa[i,j] = rho*dy*(u_values[i+1,j] - u_values[i,j]) + rho*dx*(v_values[i,j+1] - v_values[i,j])
print("Resíduo de massa máximo:", np.max(np.abs(res_massa)))

# 2. Paredes (devem ser exatamente 0)
print("u nas paredes laterais:", np.max(np.abs(u_values[0,:])), np.max(np.abs(u_values[N_x,:])))
print("v no fundo e na tampa: ", np.max(np.abs(v_values[:,0])), np.max(np.abs(v_values[:,N_y])))

# 3. Vazão líquida na linha vertical central (cavidade fechada: deve ser ~0)
print("Vazão em x = 0.5:", np.sum(u_values[N_x//2, :]) * dy)

# 4. Magnitudes (devem ser menores que 1)
print("max|u|/U =", np.max(np.abs(u_values))/U, "  max|v|/U =", np.max(np.abs(v_values))/U)

# 5. Perfis nas linhas centrais
print("u/U em x = 0.5 (de baixo p/ cima):")
print(np.round(u_values[N_x//2, :]/U, 3))
print("v/U em y = 0.5 (esq. p/ dir.):")
print(np.round(v_values[:, N_y//2]/U, 3))
print("min u/U =", np.min(u_values[N_x//2, :])/U,
      "| max v/U =", np.max(v_values[:, N_y//2])/U,
      "| min v/U =", np.min(v_values[:, N_y//2])/U)

## Agora resolvendo a equação de energia
## Como já estamos no regime permanente:
A_P_0 = 0.0

for j in range(N_y):
    for i in range(N_x): ## Varrer todos os V.C

        ## velocidades nas faces do volume de pressão (já estão nas faces: sem média)
        u_e = u_values[i+1,j]
        u_w = u_values[i,j]
        v_n = v_values[i,j+1]
        v_s = v_values[i,j]

        ## Peclet de cada face (energia: Gamma no lugar de mu)
        Pe_e = rho * u_e * dx/gama
        Pe_w = rho * u_w * dx/gama
        Pe_n = rho * v_n * dy/gama
        Pe_s = rho * v_s * dy/gama

        if esquema == "wuds":
            alfa_e = Pe_e**2/(10 + 2*(Pe_e**2)) * np.sign(Pe_e)
            alfa_w = Pe_w**2/(10 + 2*(Pe_w**2)) * np.sign(Pe_w)
            alfa_n = Pe_n**2/(10 + 2*(Pe_n**2)) * np.sign(Pe_n)
            alfa_s = Pe_s**2/(10 + 2*(Pe_s**2)) * np.sign(Pe_s)

            beta_e = (1 + 0.005 * (Pe_e**2))/(1 + 0.05 * (Pe_e**2))
            beta_w = (1 + 0.005 * (Pe_w**2))/(1 + 0.05 * (Pe_w**2))
            beta_n = (1 + 0.005 * (Pe_n**2))/(1 + 0.05 * (Pe_n**2))
            beta_s = (1 + 0.005 * (Pe_s**2))/(1 + 0.05 * (Pe_s**2))

        if esquema =="uds":
            alfa_e = 0.5 * np.sign(Pe_e)
            alfa_w = 0.5 * np.sign(Pe_w)
            alfa_n = 0.5 * np.sign(Pe_n)
            alfa_s = 0.5 * np.sign(Pe_s)

            beta_e = 1.0
            beta_w = 1.0
            beta_n = 1.0
            beta_s = 1.0

        if esquema == "expo":
            ## alfa: forma equivalente sem 0/0
            alfa_e = 0.5 - 1.0/(1.0 + np.exp(Pe_e/2))
            alfa_w = 0.5 - 1.0/(1.0 + np.exp(Pe_w/2))
            alfa_n = 0.5 - 1.0/(1.0 + np.exp(Pe_n/2))
            alfa_s = 0.5 - 1.0/(1.0 + np.exp(Pe_s/2))

            ## Para evitar 0/0, precisamos avaliar o valor de Pe
            if abs(Pe_e) > 1.0e-8:
                beta_e = Pe_e * np.exp(Pe_e/2) / (np.exp(Pe_e) - 1)
            else:
                beta_e = 1.0
            if abs(Pe_w) > 1.0e-8:
                beta_w = Pe_w * np.exp(Pe_w/2) / (np.exp(Pe_w) - 1)
            else:
                beta_w = 1.0
            if abs(Pe_n) > 1.0e-8:
                beta_n = Pe_n * np.exp(Pe_n/2) / (np.exp(Pe_n) - 1)
            else:
                beta_n = 1.0
            if abs(Pe_s) > 1.0e-8:
                beta_s = Pe_s * np.exp(Pe_s/2) / (np.exp(Pe_s) - 1)
            else:
                beta_s = 1.0

        ## coeficientes (mesma forma das equações de u e v, com gama no lugar de mu)
        A_e = - rho * dy * u_e * (0.5 - alfa_e) + (beta_e * gama * dy/dx)
        A_w = + rho * dy * u_w * (0.5 + alfa_w) + (beta_w * gama * dy/dx)
        A_n = - rho * dx * v_n * (0.5 - alfa_n) + (beta_n * gama * dx/dy)
        A_s = + rho * dx * v_s * (0.5 + alfa_s) + (beta_s * gama * dx/dy)

        B_P = A_P_0 * phi_values_old[i,j]
        A_P = A_e + A_w + A_n + A_s                   ## volume interno

        ## Aplicando as condições de contorno de T
        ## CC: parede esquerda (T = phi_CC_left). Sem vazão; difusão até a parede (dx/2)
        if i == 0:
            A_P = A_P - A_w + 2 * gama * dy/dx
            A_w = 0.0
            B_P = B_P + 2 * gama * dy/dx * phi_CC_left

        ## CC: parede direita (T = phi_CC_right)
        if i == N_x - 1:
            A_P = A_P - A_e + 2 * gama * dy/dx
            A_e = 0.0
            B_P = B_P + 2 * gama * dy/dx * phi_CC_right

        ## CC: fundo (T = phi_CC_bot). Difusão até a parede (dy/2)
        if j == 0:
            A_P = A_P - A_s + 2 * gama * dx/dy
            A_s = 0.0
            B_P = B_P + 2 * gama * dx/dy * phi_CC_bot

        ## CC: tampa (T = phi_CC_top)
        if j == N_y - 1:
            A_P = A_P - A_n + 2 * gama * dx/dy
            A_n = 0.0
            B_P = B_P + 2 * gama * dx/dy * phi_CC_top

        ## guardando os coeficientes para o TDMA
        AP_arr[i,j] = A_P
        AE_arr[i,j] = A_e
        AW_arr[i,j] = A_w
        AN_arr[i,j] = A_n
        AS_arr[i,j] = A_s
        BP_arr[i,j] = B_P

## ---------- Solução da energia com TDMA (varreduras alternadas) ----------
RESIDUAL_T = 999999.0
k_T = 0
max_iter_T = 10000

while RESIDUAL_T > TOL and k_T < max_iter_T:

    ## Varredura em x (linha a linha): vizinhos N e S vão para o termo independente
    for j in range(N_y):
        Am = np.zeros(N_x)
        Bm = np.zeros(N_x)
        Cm = np.zeros(N_x)
        Dm = np.zeros(N_x)
        Pm = np.zeros(N_x)
        Qm = np.zeros(N_x)

        for i in range(N_x):
            if j == 0:                       ## fundo: sem vizinho sul (AS_arr = 0)
                phi_N = phi_values[i,j+1]
                phi_S = 0.0
            elif j == N_y - 1:               ## tampa: sem vizinho norte (AN_arr = 0)
                phi_N = 0.0
                phi_S = phi_values[i,j-1]
            else:
                phi_N = phi_values[i,j+1]
                phi_S = phi_values[i,j-1]

            Am[i] = AP_arr[i,j]
            Bm[i] = -AE_arr[i,j]
            Cm[i] = -AW_arr[i,j]
            Dm[i] = AN_arr[i,j]*phi_N + AS_arr[i,j]*phi_S + BP_arr[i,j]

            if i == 0:
                Pm[i] = -Bm[i]/Am[i]
                Qm[i] =  Dm[i]/Am[i]
            else:
                Pm[i] = -Bm[i]/(Am[i] + Cm[i]*Pm[i-1])
                Qm[i] = (Dm[i] - Cm[i]*Qm[i-1])/(Am[i] + Cm[i]*Pm[i-1])

        phi_values[N_x-1, j] = Qm[N_x-1]
        for i in range(N_x-2, -1, -1):
            phi_values[i,j] = Pm[i]*phi_values[i+1,j] + Qm[i]

    ## Varredura em y (coluna a coluna): vizinhos E e W vão para o termo independente
    for i in range(N_x):
        Am = np.zeros(N_y)
        Bm = np.zeros(N_y)
        Cm = np.zeros(N_y)
        Dm = np.zeros(N_y)
        Pm = np.zeros(N_y)
        Qm = np.zeros(N_y)

        for j in range(N_y):
            if i == 0:                       ## parede esquerda: sem vizinho oeste (AW_arr = 0)
                phi_E = phi_values[i+1,j]
                phi_W = 0.0
            elif i == N_x - 1:               ## parede direita: sem vizinho leste (AE_arr = 0)
                phi_E = 0.0
                phi_W = phi_values[i-1,j]
            else:
                phi_E = phi_values[i+1,j]
                phi_W = phi_values[i-1,j]

            Am[j] = AP_arr[i,j]
            Bm[j] = -AN_arr[i,j]
            Cm[j] = -AS_arr[i,j]
            Dm[j] = AE_arr[i,j]*phi_E + AW_arr[i,j]*phi_W + BP_arr[i,j]

            if j == 0:
                Pm[j] = -Bm[j]/Am[j]
                Qm[j] =  Dm[j]/Am[j]
            else:
                Pm[j] = -Bm[j]/(Am[j] + Cm[j]*Pm[j-1])
                Qm[j] = (Dm[j] - Cm[j]*Qm[j-1])/(Am[j] + Cm[j]*Pm[j-1])

        phi_values[i, N_y-1] = Qm[N_y-1]
        for j in range(N_y-2, -1, -1):
            phi_values[i,j] = Pm[j]*phi_values[i,j+1] + Qm[j]

    ## Resíduo por balanço em cada VC (mesma forma da Lista 3)
    RESIDUAL_T_values = np.zeros((N_x, N_y))
    for j in range(N_y):
        for i in range(N_x):
            RES = BP_arr[i,j] - AP_arr[i,j]*phi_values[i,j]
            if i > 0:
                RES = RES + AW_arr[i,j]*phi_values[i-1,j]
            if i < N_x - 1:
                RES = RES + AE_arr[i,j]*phi_values[i+1,j]
            if j > 0:
                RES = RES + AS_arr[i,j]*phi_values[i,j-1]
            if j < N_y - 1:
                RES = RES + AN_arr[i,j]*phi_values[i,j+1]
            RESIDUAL_T_values[i,j] = np.abs(RES)
    RESIDUAL_T = np.max(RESIDUAL_T_values)
    k_T = k_T + 1

if RESIDUAL_T <= TOL:
    print(f"Energia convergiu em {k_T} iterações, resíduo = {RESIDUAL_T:.2e}")
else:
    print(f"Energia: limite de iterações atingido, resíduo = {RESIDUAL_T:.2e}")
print("T mínima e máxima:", np.min(phi_values), np.max(phi_values))

## ================== SALVAR RESULTADOS (para os plots) ==================
np.savez(f"resultados/resultado_{esquema}_N{N_x}_Re{Re}.npz",
         u=u_values, v=v_values, p=p_values, T=phi_values,
         U=U, Re=Re, N_x=N_x, N_y=N_y, L_x=L_x, L_y=L_y,
         u_CC_top=u_CC_top, esquema=esquema, gama=gama,
         phi_CC_left=phi_CC_left, phi_CC_right=phi_CC_right,
         phi_CC_bot=phi_CC_bot, phi_CC_top=phi_CC_top)